"""Read-only financial analysis for the answering agent, before the writing step."""
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from decimal import Decimal as D, localcontext
from itertools import pairwise
import re

from app.agents.answer_evidence import AnswerEvidence, INDICATORS
from app.agents.answer_questions import requested_years
from app.models.assessment import AnswerContext, Signal, Topic
from app.models.publication_format import day, money, pct
from app.models.schemas import ReportComparison, ReportMetric


@dataclass(frozen=True)
class Finding:
    """A complete, independently citable observation. Never add synthetic report metrics."""
    key: str
    title: str
    topic: Topic
    text: str
    references: tuple[str, ...]
    method: str
    priority: int


@dataclass(frozen=True)
class Pair:
    old: D
    new: D
    points: tuple[ReportMetric, ...]

    @property
    def delta(self) -> D:
        return self.new - self.old

    def ratio(self, other: "Pair") -> "Pair | None":
        if min(other.old, other.new) <= 0:
            return None
        return Pair(self.old / other.old, self.new / other.new, self.points + other.points)

    def less(self, other: "Pair") -> "Pair":
        return Pair(self.old - other.old, self.new - other.new, self.points + other.points)

    def percentages(self) -> str:
        return f"{pct(self.old)} to {pct(self.new)}"


def signed(amount: D, unit: str) -> str:
    return ("+" if amount > 0 else "") + money(amount, unit)


def points(delta: D) -> str:
    return f"{delta * 100:+.2f} percentage points"


def _source(evidence: AnswerEvidence, p: ReportMetric) -> tuple:
    source = evidence.records[p.evidence_id].source
    return source.name, source.reporting_basis, getattr(source, "issuer_id", None)


class Statements:
    """One frequency and one cutoff. Do not backfill a disputed latest fiscal period."""

    def __init__(self, evidence: AnswerEvidence, frequency: str, eligible: dict[str, ReportMetric]):
        self.currency = evidence.currency
        self.frequency = frequency
        self.evidence = evidence
        self.rows: dict[tuple[date, str], list[ReportMetric]] = defaultdict(list)
        self.ends: set[date] = set()
        self.facts: list[Finding] = []
        for row in evidence.metrics:
            if not row.period or row.period.label != frequency or row.period.end > evidence.cutoff:
                continue
            if row.kind not in {"derived", "observed"}:
                continue
            self.ends.add(row.period.end)
            self.rows[row.period.end, row.metric].append(row)
        self.eligible = eligible
        self.end = max(self.ends, default=None)
        self.previous = self.year_before(self.end) if self.end else None

    def year_before(self, end: date) -> date | None:
        dates = [d for d in self.ends if 350 <= (end - d).days <= 380]
        return dates[0] if len(dates) == 1 else None

    def row(self, end: date, metric: str, unit: str | None = None) -> ReportMetric | None:
        candidates = self.rows.get((end, metric), ())
        if not candidates or any(p.metric_id not in self.eligible for p in candidates):
            return None
        selected = candidates[0]
        if selected.unit != (unit or self.currency) or any(
            (p.value, p.unit, p.kind, p.method, p.period.start, _source(self.evidence, p)) !=
            (selected.value, selected.unit, selected.kind, selected.method, selected.period.start,
             _source(self.evidence, selected)) for p in candidates[1:]
        ):
            return None
        if selected.period.start and selected.period.start != end:
            duration = (end - selected.period.start).days + 1
            if not (350 <= duration <= 380 if self.frequency == "annual" else 80 <= duration <= 105):
                return None
        elif selected.period.start == end and metric not in {
            "Total assets", "Stockholders equity", "Invested capital", "Inventory", "Total debt",
            "Cash and equivalents", "Current debt", "Advances", "Deposits",
        }:
            return None
        return selected

    def pair(self, metric: str, unit: str | None = None) -> Pair | None:
        if not self.previous or not self.end:
            return None
        first = self.row(self.previous, metric, unit)
        last = self.row(self.end, metric, unit)
        if not first or not last or not ReportComparison.between(first, last):
            return None
        if _source(self.evidence, first) != _source(self.evidence, last):
            return None
        return Pair(first.value, last.value, (first, last))

    def add(self, key: str, title: str, topic: Topic, text: str, method: str,
            priority: int, *series: Pair) -> None:
        inputs = [row for item in series for row in item.points]
        if not inputs or len({_source(self.evidence, row) for row in inputs}) != 1:
            return
        # Fiscal duration must match for flows. Point-in-time balances may omit a start.
        starts: dict[date, set[date]] = defaultdict(set)
        for row in inputs:
            if row.period.start and row.period.start != row.period.end:
                starts[row.period.end].add(row.period.start)
        if any(len(days) > 1 for days in starts.values()):
            return
        period = "Year" if self.frequency == "annual" else "Quarter"
        self.facts.append(Finding(
            f"{self.frequency}_{key}", title, topic,
            f"{period} ended {day(self.end)} vs a year earlier: {text}",
            tuple(dict.fromkeys(p.metric_id for p in inputs)), method, priority,
        ))

    def growth(self) -> None:
        sales = self.pair("Revenue")
        if not sales or min(sales.old, sales.new) <= 0:
            return
        growth = sales.delta / sales.old
        older = self.year_before(self.previous)
        prior = self.row(older, "Revenue") if older else None
        if prior and prior.value > 0 and ReportComparison.between(prior, sales.points[0]):
            last_growth = sales.old / prior.value - 1
            swing = growth - last_growth
            pace = "accelerated" if swing > 0 else "slowed" if swing < 0 else "held steady"
            message = (f"revenue growth {pace} from {pct(last_growth)} to {pct(growth)} "
                       f"across consecutive year-over-year comparisons.")
            if self.frequency == "annual":
                rate = (sales.new / prior.value).sqrt() - 1
                message += f" The two-year compound annual rate was {pct(rate)}."
            self.add("pace", "Growth trajectory", "sales", message,
                     "Compare consecutive annual growth rates on three matched fiscal observations.",
                     4, sales, Pair(prior.value, sales.old, (prior,)))
        operating = self.pair("Operating income")
        if operating and sales.delta > 0:
            incremental = operating.delta / sales.delta
            base = operating.old / sales.old
            effect = ("New sales carried a lower operating return than the prior average."
                      if incremental < base else "The added operating profit outpaced the previous margin."
                      if incremental > base else "The prior margin held on additional revenue.")
            if operating.delta < 0:
                effect = "Operating profit contracted despite the additional revenue."
            self.add("incremental", "Operating leverage", "profitability",
                     f"operating profit changed by {signed(operating.delta, self.currency)} on "
                     f"{money(sales.delta, self.currency)} of additional revenue. The incremental margin "
                     f"was {pct(incremental)} versus a prior margin of {pct(base)}. {effect}",
                     "Change in operating income divided by the change in revenue.", 5, sales, operating)
        profit = self.pair("Net income")
        shares = self.pair("Diluted average shares", "shares")
        eps = self.pair("Diluted EPS", self.currency + "/share")
        if profit and eps and shares and min(profit.old, profit.new, eps.old, eps.new, shares.old, shares.new) > 0:
            if any(abs(n / count - per_share) > D("0.005") for n, count, per_share in (
                (profit.old, shares.old, eps.old), (profit.new, shares.new, eps.new),
            )):
                return
            shift = profit.new / shares.new - profit.new / shares.old
            self.add("dilution", "Per-share growth", "earnings",
                     f"net income changed {pct(profit.delta / profit.old, True)} and diluted EPS changed "
                     f"{pct(eps.delta / eps.old, True)}. At current earnings, the change in diluted share "
                     f"count contributed {signed(shift, self.currency + '/share')} per share.",
                     "Hold current profit fixed and substitute the previous diluted share count.",
                     6, profit, shares, eps)

    def costs(self) -> None:
        sales = self.pair("Revenue")
        gross = self.pair("Gross profit")
        operating = self.pair("Operating income")
        if not sales or not gross or not operating or min(sales.old, sales.new) <= 0:
            return
        gm = gross.ratio(sales)
        om = operating.ratio(sales)
        spread = gm.less(om)
        if gm.delta > 0 > om.delta:
            meaning = "The wider cost gap more than absorbed the gross margin improvement."
        elif gm.delta < 0 < om.delta:
            meaning = "A smaller gap offset the pressure on gross profit."
        elif spread.delta > 0:
            meaning = "More revenue was absorbed between gross and operating profit."
        elif spread.delta < 0:
            meaning = "Less revenue was absorbed between gross and operating profit."
        else:
            meaning = "The entire operating margin change came through gross margin."
        self.add("costs", "Where margins changed", "profitability",
                 f"gross margin changed by {points(gm.delta)} and operating margin by {points(om.delta)}. "
                 f"The gap moved from {spread.percentages()}. {meaning}",
                 "Gross profit less operating income, divided by revenue in each matching period.",
                 2 if gm.delta * om.delta < 0 else 6, spread)

    def cash(self) -> None:
        cash = self.pair("Operating cash flow")
        profit = self.pair("Net income")
        sales = self.pair("Revenue")
        if not cash:
            return
        conversion = cash.ratio(profit) if profit else None
        if conversion:
            comment = ("Operating cash flow fell below reported profit."
                       if conversion.old >= 1 > conversion.new else
                       "Operating cash flow caught up with reported profit."
                       if conversion.old < 1 <= conversion.new else
                       "A smaller share of profit turned into operating cash."
                       if conversion.delta < 0 else "More cash was generated relative to reported profit."
                       if conversion.delta > 0 else "Cash generation kept pace with profit.")
            self.add("conversion", "Cash backing of earnings", "cash",
                     f"operating cash flow as a share of net income moved from {conversion.percentages()}. {comment}",
                     "Operating cash flow divided by positive net income.", 1 if conversion.delta < 0 else 5, conversion)
        elif profit and profit.new <= 0:
            self.add("loss_cash", "Cash during losses", "cash",
                     f"net income was {money(profit.new, self.currency)} while operating cash flow was "
                     f"{money(cash.new, self.currency)}. A cash-to-profit ratio would be misleading.",
                     "Compare the signed totals when current profit is zero or negative.", 4, cash, profit)
        cap = self.pair("Capital expenditure")
        free = self.pair("Free cash flow")
        if cap:
            spend = Pair(abs(cap.old), abs(cap.new), cap.points)
            calculated = cash.less(spend)
            # Fill a missing period only when every available reported total agrees.
            for end, expected in ((self.previous, calculated.old), (self.end, calculated.new)):
                if (end, "Free cash flow") in self.rows:
                    actual = self.row(end, "Free cash flow")
                    if not actual or actual.value != expected:
                        return
            if free and (free.old != calculated.old or free.new != calculated.new):
                return
            free = free or calculated
            offset = ""
            if cash.delta < 0 and spend.delta < 0:
                offset = (" Lower investment cushioned the operating cash decline."
                          if free.delta < 0 else " Lower spending offset the entire fall in operating cash.")
            elif cash.delta > 0 and spend.delta > 0:
                offset = (" Additional spending absorbed the entire operating cash gain."
                          if free.delta <= 0 else " Higher investment absorbed part of the operating cash gain.")
            elif cash.delta == 0 and spend.delta:
                offset = " The movement came entirely from capital spending."
            self.add("bridge", "What moved free cash flow", "cash",
                     f"operating cash flow changed by {signed(cash.delta, self.currency)}, capital spending by "
                     f"{signed(spend.delta, self.currency)} and free cash flow by {signed(free.delta, self.currency)}."
                     f"{offset}", "Free cash flow = operating cash flow less absolute capital expenditure.",
                     2 if cash.delta * spend.delta > 0 else 5, cash, spend, free)
        margin = free.ratio(sales) if free and sales else None
        if margin:
            self.add("fcf_margin", "Cash left after investment", "cash",
                     f"free cash flow per unit of revenue moved from {margin.percentages()} "
                     f"({points(margin.delta)}).",
                     "Free cash flow divided by revenue. Derive missing free cash flow from operations less capex.",
                     4, margin)
        if free and (dividends := self.pair("Common dividends paid")) and dividends.new:
            payout = abs(dividends.new)
            cushion = free.new - payout
            self.add("dividends", "Dividend funding", "income",
                     f"free cash flow was {free.new / payout:.2f}× the common dividend payment. "
                     f"Cash after that distribution was {money(cushion, self.currency)}.",
                     "Current free cash flow less the absolute cash dividend paid.", 5, free, dividends)

    def balance(self) -> None:
        debt = self.pair("Total debt")
        cash = self.pair("Cash and equivalents")
        if debt and cash and min(debt.old, debt.new, cash.old, cash.new) >= 0:
            net = debt.less(cash)
            explanation = ""
            if debt.delta < 0 < net.delta:
                explanation = " Cash declined faster than borrowings, weakening the net position."
            elif debt.delta > 0 > net.delta:
                explanation = " The cash increase more than offset the additional debt."
            elif net.old >= 0 > net.new:
                explanation = " Cash now exceeds total debt."
            elif net.old < 0 <= net.new:
                explanation = " The previous net cash cushion disappeared."
            self.add("leverage", "Net borrowing exposure", "debt",
                     f"debt changed by {signed(debt.delta, self.currency)} and cash by "
                     f"{signed(cash.delta, self.currency)}. Net debt moved from {money(net.old, self.currency)} "
                     f"to {money(net.new, self.currency)}.{explanation}",
                     "Total debt less cash and equivalents. A negative amount represents net cash.",
                     3 if explanation else 7, net)
        due = self.pair("Current debt")
        cover = cash.ratio(due) if cash and due else None
        if cover and min(cash.old, cash.new) >= 0:
            comment = ("Cash alone did not cover current debt at period end."
                       if cover.new < 1 else "This coverage excludes other near-term commitments.")
            self.add("liquidity", "Near-term borrowing cover", "liquidity",
                     f"cash relative to current debt moved from {cover.old:.2f}× to {cover.new:.2f}×. {comment}",
                     "Cash and equivalents divided by positive current debt.", 5, cover)
        inventory = self.pair("Inventory")
        sales = self.pair("Revenue")
        if inventory and sales and min(inventory.old, inventory.new, sales.old, sales.new) > 0:
            growth = inventory.delta / inventory.old
            gap = growth - sales.delta / sales.old
            if abs(gap) >= D("0.05"):
                test = ("Check the next sell-through figures before inferring excess stock."
                        if gap > 0 else "Check replenishment and product mix before inferring shortages.")
                self.add("stock", "Inventory versus sales", "risk",
                         f"inventory growth was {pct(growth)}, {abs(gap) * 100:.2f} percentage points "
                         f"{'above' if gap > 0 else 'below'} revenue growth. {test}",
                         "Compare year-over-year ending inventory growth with matched sales growth.", 5,
                         inventory, sales)

    def returns(self) -> None:
        if self.frequency != "annual":
            return
        income, sales = self.pair("Net income"), self.pair("Revenue")
        assets, equity = self.pair("Total assets"), self.pair("Stockholders equity")
        avg_assets = (assets.new + assets.old) / 2 if assets and min(assets.old, assets.new) > 0 else None
        if income and sales and avg_assets and equity and min(sales.new, equity.old, equity.new) > 0:
            avg_equity = (equity.new + equity.old) / 2
            margin = income.new / sales.new
            turnover = sales.new / avg_assets
            multiplier = avg_assets / avg_equity
            self.add("dupont", "Drivers of return on equity", "profitability",
                     f"return on average equity was {pct(income.new / avg_equity)}. It combines a "
                     f"{pct(margin)} net margin, {turnover:.2f}× asset turnover and a {multiplier:.2f}× "
                     "equity multiplier. The multiplier amplifies both profits and losses.",
                     "DuPont decomposition using net income, revenue and average total assets and equity.",
                     5, income, sales, assets, equity)
        if income and avg_assets and (cash := self.pair("Operating cash flow")):
            gap = income.new - cash.new
            self.add("accruals", "Profit versus operating cash", "earnings",
                     f"net income less operating cash flow was {money(gap, self.currency)}, "
                     f"or {pct(gap / avg_assets)} of average assets. Timing differences can affect this gap.",
                     "Net income less operating cash flow divided by average total assets.", 7, income, cash, assets)
        # Derive NOPAT only when a source supplies the rate. Never infer tax from net profit.
        rate = self.pair("Effective tax rate", "fraction")
        capital = self.pair("Invested capital")
        op = self.pair("Operating income")
        if rate and capital and op and 0 <= rate.new <= 1 and min(capital.old, capital.new) > 0:
            roic = op.new * (1 - rate.new) / ((capital.old + capital.new) / 2)
            self.add("roic", "Capital efficiency", "profitability",
                     f"estimated return on average invested capital was {pct(roic)} using the effective tax rate.",
                     "Operating income after estimated tax divided by average invested capital.", 5, rate, capital, op)

    def banking(self) -> None:
        for key, metric, title, topic, implication in (
            ("nim", "Net interest margin", "Lending spread", "profitability",
             "Compare loan yields with funding costs to identify the source of the spread change."),
            ("casa", "CASA ratio", "Deposit mix", "liquidity",
             "The deposit mix helps assess funding costs alongside actual rates paid."),
            ("gnpa", "Gross NPA ratio", "Asset quality", "risk",
             "Check fresh delinquencies, recoveries and write-offs before attributing the movement."),
            ("nnpa", "Net NPA ratio", "Residual credit exposure", "risk",
             "Compare the net ratio with provisioning and gross impaired loans."),
            ("cet", "CET1 ratio", "Capital resilience", "risk",
             "Capital strength also depends on risk-weighted asset growth and applicable requirements."),
        ):
            pair = self.pair(metric, "fraction")
            if pair and max(abs(pair.old), abs(pair.new)) <= 1:
                self.add(key, title, topic, f"{metric} moved from {pair.percentages()} "
                         f"({points(pair.delta)}). {implication}", "Reported ratio change in percentage points.",
                         2 if key in {"nim", "gnpa"} else 4, pair)
        loans, deposits = self.pair("Advances"), self.pair("Deposits")
        funding = loans.ratio(deposits) if loans and deposits else None
        if funding and min(loans.old, loans.new) > 0:
            self.add("funding", "Loan growth and funding", "liquidity",
                     f"advances relative to deposits moved from {funding.percentages()}. "
                     "Compare the funding mix with the cost of borrowing.",
                     "Advances divided by deposits for the same entity and period.", 3, funding)


def _market(evidence: AnswerEvidence, eligible: dict[str, ReportMetric]) -> list[Finding]:
    facts = []

    def latest(name: str, unit: str, age: int = 10) -> ReportMetric | None:
        rows = [m for m in evidence.metrics if m.metric == name and m.period and m.period.end <= evidence.cutoff]
        end = max((m.period.end for m in rows), default=None)
        if not end or (evidence.cutoff - end).days > age:
            return None
        rows = [m for m in rows if m.period.end == end]
        if any(m.metric_id not in eligible or m.unit != unit or m.value != rows[0].value for m in rows):
            return None
        return rows[0]

    pe, forward = latest("Trailing P/E", "x"), latest("Forward P/E", "x")
    if (pe and forward and pe.period.end == forward.period.end and min(pe.value, forward.value) > 0
            and _source(evidence, pe) == _source(evidence, forward)
            and pe.as_of == forward.as_of):
        growth = pe.value / forward.value - 1
        facts.append(Finding("implied_earnings", "Earnings embedded in the price", "valuation",
                             f"At {day(pe.period.end)}, {pe.value:.2f}× trailing and {forward.value:.2f}× forward "
                             f"earnings imply a {pct(growth, True)} difference between forecast and trailing EPS "
                             "at the same price. This depends on comparable EPS definitions.",
                             (pe.metric_id, forward.metric_id), "Trailing P/E divided by forward P/E, less one.", 4))
    median = latest("5-year median · Trailing P/E", "x", 155)
    if pe and median and median.period.end <= pe.period.end and min(median.value, pe.value) > 0:
        gap = pe.value / median.value - 1
        difference = (f"{pct(abs(gap))} {'above' if gap > 0 else 'below'}" if gap else "equal to")
        facts.append(Finding("historical_pe", "Valuation against history", "valuation",
                             f"On {day(pe.period.end)} the trailing P/E was {pe.value:.2f}×, "
                             f"{difference} the five-year median of "
                             f"{median.value:.2f}× through {day(median.period.end)}. The comparison does not set fair value.",
                             (pe.metric_id, median.metric_id), "Trailing multiple divided by its median, less one.", 3))
    close = latest("Unadjusted closing price", evidence.currency)
    sma = latest("20-session SMA", evidence.currency)
    if close and sma and close.period.end == sma.period.end and close.price_basis != "snapshot" and min(close.value, sma.value) > 0:
        gap = close.value / sma.value - 1
        relative = f"{pct(abs(gap))} {'above' if gap > 0 else 'below'}" if gap else "equal to"
        message = f"At {day(close.period.end)}, the close was {relative} its 20-session average."
        refs = [close.metric_id, sma.metric_id]
        volume = latest("Recent versus prior 20-session average volume", "fraction")
        if volume and volume.period.end == close.period.end:
            message += f" Average volume changed {pct(volume.value, True)} versus the prior 20 sessions."
            refs.append(volume.metric_id)
        facts.append(Finding("price_trend", "Price and participation", "trend", message, tuple(refs),
                             "Unadjusted close divided by the same-day 20-session moving average, less one.", 3))
    var = latest("Historical VaR (1 day, 95%)", "fraction")
    tail = latest("Expected shortfall (1 day, 95%)", "fraction")
    if var and tail and var.period == tail.period and var.evidence_id == tail.evidence_id and 0 < var.value <= tail.value:
        facts.append(Finding("tail_losses", "Historical downside", "risk",
                             f"Through {day(var.period.end)}, the one-day 95% historical loss threshold was "
                             f"{pct(var.value)}. Losses in the tail averaged {pct(tail.value)}. "
                             "Future losses can exceed both figures.", (var.metric_id, tail.metric_id),
                             "One-day historical VaR and expected shortfall from the same return window.", 4))
    return facts


def _lender(evidence: AnswerEvidence, eligible: dict[str, ReportMetric]) -> bool:
    return (
        bool(evidence.valuation and evidence.valuation.primary_method == "Residual income")
        or bool(re.search(r"\b(?:banks?|banking|nbfc|credit services)\b",
                          evidence.sector + " " + evidence.industry, re.I))
        or any(m.metric in {"Gross NPA ratio", "Net interest margin", "CET1 ratio"} for m in eligible.values())
    )


_OPERANDS = {
    "margin": ("Operating income", "Revenue"),
    "net_margin": ("Net income", "Revenue"),
    "gross_margin": ("Gross profit", "Revenue"),
    "free_cash": ("Operating cash flow", "Capital expenditure"),
}


def _calculate(rows: Statements, end: date, key: str) -> tuple[D, ReportMetric, ReportMetric] | None:
    first, second = (rows.row(end, name) for name in _OPERANDS[key])
    if not first or not second or first.period.start != second.period.start:
        return None
    if _source(rows.evidence, first) != _source(rows.evidence, second):
        return None
    if key == "free_cash":
        return first.value - abs(second.value), first, second
    if second.value > 0:
        return first.value / second.value, first, second
    return None


def supplement(context: AnswerContext, evidence: AnswerEvidence, choices: dict[str, Signal]) -> None:
    """Fill absent answer measures from compatible inputs. Leave the original statements intact."""
    if context.restricted or not evidence.currency or requested_years(context.question):
        return
    q = context.question.lower()
    if re.search(r"\b(?:qoq|sequential|q[1-4])\b|previous quarter|quarter.over.quarter", q):
        return
    eligible = evidence.eligible_metrics()
    if _lender(evidence, eligible):
        return
    frequency = "quarterly" if "quarter" in q else "annual"
    rows = Statements(evidence, frequency, eligible)
    if not rows.end or (evidence.cutoff - rows.end).days > (155 if frequency == "quarterly" else 475):
        return
    for rule in INDICATORS:
        key = rule.key
        if key not in _OPERANDS or context.targeted and rule.topic not in context.topics:
            continue
        # Never calculate through an existing but disputed, untrusted or differently defined total.
        if (rows.end, rule.metric) in rows.rows:
            continue
        current = _calculate(rows, rows.end, key)
        if current is None:
            continue
        value, a, b = current
        cash = key == "free_cash"
        method = ("operating cash flow less absolute capital expenditure" if cash else
                  f"{a.metric.lower()} divided by revenue")
        def display(amount: D) -> str:
            return money(amount, rows.currency) if cash else pct(amount)
        period = f"{'Quarter' if frequency == 'quarterly' else 'Year'} ended {day(rows.end)}"
        text = f"Calculated {rule.metric.lower()} was {display(value)} ({method})."
        refs = [a.metric_id, b.metric_id]
        prior = _calculate(rows, rows.previous, key) if rows.previous else None
        if prior and (rows.previous, rule.metric) in rows.rows:
            reported = rows.row(rows.previous, rule.metric, rows.currency if cash else "fraction")
            if not reported or reported.value != prior[0]:
                prior = None
        if prior and rows.pair(a.metric) and rows.pair(b.metric):
            previous, old_a, old_b = prior
            delta = signed(value - previous, rows.currency) if cash else points(value - previous)
            text += f" A year earlier it was {display(previous)}, a change of {delta}."
            refs.extend([old_a.metric_id, old_b.metric_id])
        choices[key] = Signal(
            key=key, topic=rule.topic, label=rule.metric, fact=text, period=period,
            references=tuple(refs), meaning=rule.interpretation, watch=rule.monitor,
            direction="context", basis="calculated_change" if len(refs) == 4 else "calculation",
        )


def derive_findings(context: AnswerContext, evidence: AnswerEvidence) -> list[Finding]:
    """Compute a small, question-specific set. Only the report's admitted inputs participate."""
    if context.restricted or not evidence.currency or requested_years(context.question):
        return []
    eligible = evidence.eligible_metrics()
    lending = _lender(evidence, eligible)
    q = context.question.lower()
    annual = bool(re.search(r"\b(?:annual\w*|fiscal year|yearly|fy)\b", q))
    quarterly = bool(re.search(r"\b(?:quarter\w*|q[1-4]|qoq|sequential)\b", q))
    sequential = bool(re.search(r"\bqoq\b|quarter.over.quarter|sequential|previous quarter", q))
    yoy = bool(re.search(r"\byoy\b|year.over.year|year.on.year|year earlier", q))
    broad = context.investment or not context.targeted or len(context.topics) >= 3
    with localcontext() as arithmetic:
        arithmetic.prec = 38
        results = _market(evidence, eligible) if not (annual or quarterly) or broad else []
        for label, max_age in (("quarterly", 155), ("annual", 475)):
            if label == "quarterly" and ((annual and not quarterly) or (sequential and not yoy)):
                continue
            if label == "annual" and quarterly and not annual:
                continue
            rows = Statements(evidence, label, eligible)
            if not rows.previous or (evidence.cutoff - rows.end).days > max_age:
                continue
            if lending:
                rows.banking()
            else:
                rows.cash()
                rows.costs()
                rows.growth()
                rows.balance()
                rows.returns()
            results.extend(rows.facts)
    if not broad:
        results = [item for item in results if item.topic in context.topics]
    # Preserve breadth. An extra annual version of a ratio comes after a distinct finding.
    def priority(item: Finding):
        return (item.topic not in context.topics, item.priority, item.key.startswith("annual_"))
    results.sort(key=priority)
    seen = set()
    primary, secondary = [], []
    for item in results:
        (secondary if item.title in seen else primary).append(item)
        seen.add(item.title)
    return (primary + secondary)[:10]


def finding_signal(finding: Finding) -> Signal:
    return Signal(key=finding.key, label=finding.title, topic=finding.topic, fact=finding.text,
                  meaning=finding.method, direction="context", basis="interpretation",
                  references=finding.references, watch="Recheck this relationship in the next comparable period.")
