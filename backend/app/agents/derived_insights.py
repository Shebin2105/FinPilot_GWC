"""Financial comparisons for the publication, using only validated report operands.

References point to report metrics. Each metric retains its date, unit, source
and input evidence. For path-dependent calculations the endpoint metrics also
link to the complete sequence of closing prices in the same evidence record.
"""
from collections import defaultdict
from datetime import timedelta
from decimal import Decimal as D
from itertools import pairwise

from app.models.publication_format import day, money, multiple, pct
from app.models.schemas import DerivedInsight, FinalReport, ReportMetric, comparable_periods
from app.tools.sessions import session_for
from app.tools.technical_indicators import verified_sma20, volatility

GROWTH_GAP = D("0.05")
CLOSE = "Unadjusted closing price"
ANNUAL = "annual"
QUARTER = "quarterly"
QUOTE = "quote date"


def _change(old, new):
    if old > 0:
        return pct((new - old) / old, signed=True)
    return None


def _signed(delta, unit):
    return ("+" if delta > 0 else "") + money(delta, unit)


def _insight(key, topic, priority, title, text, points, value=None, unit=None, caveats=()):
    return DerivedInsight(
        id=key, topic=topic, priority=priority, title=title, text=text,
        references=list(dict.fromkeys(p.metric_id for p in points)),
        value=value, unit=unit, caveats=list(caveats),
    )


class _Inputs:
    """Index by actual statement end. A missing latest period cannot silently roll back."""

    def __init__(self, report):
        self.cutoff = report.brief.as_of
        self.currency = report.brief.currency
        self.exchange = report.brief.exchange
        self.sources = {e.evidence_id: e for e in report.evidence}
        disputed = {eid for c in report.conflicts for eid in c.evidence_ids}
        self.rows = defaultdict(dict)
        self.ends = defaultdict(set)
        for p in report.metrics:
            if (not p.period or p.period.end > report.brief.as_of or p.kind not in {"observed", "derived"}
                    or p.evidence_id not in self.sources):
                continue
            source = self.source(p)
            if source.listing and source.listing != report.brief.ticker:
                continue
            label, end = p.period.label, p.period.end
            if label not in {ANNUAL, QUARTER, "daily", QUOTE}:
                continue
            if label in {ANNUAL, QUARTER} and p.period.start:
                duration = (end - p.period.start).days + 1
                if not (350 <= duration <= 380 if label == ANNUAL else 80 <= duration <= 105):
                    continue
            if label in {"daily", QUOTE} and session_for(self.exchange, end).status == "closed":
                continue
            self.ends[label].add(end)
            row = self.rows[label, end]
            if (p.evidence_id in disputed or source.reporting_basis == "standalone"
                    or any(x in disputed for x in p.input_evidence_ids)
                    or abs(p.value.adjusted()) > 24):
                row[p.metric] = None
            elif p.metric not in row:
                row[p.metric] = p
            else:
                previous = row[p.metric]
                if previous and (previous.unit != p.unit or previous.value != p.value
                                 or self.basis(previous) != self.basis(p)):
                    row[p.metric] = None

    def source(self, p):
        return self.sources[p.evidence_id].source

    def basis(self, p):
        source = self.source(p)
        return source.reporting_basis, getattr(source, "issuer_id", None)

    def compatible(self, *points):
        return all(points) and len({self.basis(p) for p in points}) == 1

    def latest(self, label):
        return max(self.ends[label], default=None)

    def get(self, label, name, end=None, unit=None):
        p = self.rows.get((label, end or self.latest(label)), {}).get(name)
        if p and p.unit == (unit or self.currency):
            return p

    def pair(self, name, label=ANNUAL, unit=None):
        new = self.get(label, name, unit=unit)
        if not new:
            return None
        candidates = [self.get(label, name, d, unit) for d in self.ends[label]
                      if 350 <= (new.period.end - d).days <= 380]
        if len(candidates) == 1:
            old = candidates[0]
            if (self.compatible(old, new) and comparable_periods(old.period, new.period)
                    and old.method == new.method):
                return old, new

    def closes(self):
        groups = defaultdict(list)
        for end in self.ends["daily"]:
            p = self.get("daily", CLOSE, end)
            if p and p.value > 0 and p.price_basis != "snapshot":
                groups[p.evidence_id].append(p)
        pairs = [(min(group, key=lambda p: p.period.end), max(group, key=lambda p: p.period.end))
                 for group in groups.values() if len(group) >= 2]
        return max(pairs, key=lambda pair: (pair[1].period.end, -pair[0].period.end.toordinal()), default=None)


def _performance(a, closes):
    annual = a.pair("Net income")
    if closes and annual and annual[0].value > 0:
        start, finish = closes
        old, new = annual
        change = finish.value / start.value - 1
        references = [*closes, *annual]
        text = (f"The share price changed {pct(change, signed=True)} from {day(start.period.end)} to "
                f"{day(finish.period.end)}. Annual net income changed {_change(old.value, new.value)} "
                f"year over year to {day(new.period.end)}")
        quarter = a.pair("Net income", QUARTER)
        if quarter and quarter[0].value > 0 and a.compatible(*annual, *quarter):
            text += (f", versus {_change(quarter[0].value, quarter[1].value)} for the quarter "
                     f"ended {day(quarter[1].period.end)}")
            references.extend(quarter)
        yield _insight("divergence", "synthesis", 1, "Price and earnings", text + ".", references,
                       change, "fraction", ["The periods differ. The data do not establish what moved the price."])

    quarterly = a.pair("Revenue", QUARTER)
    earnings = a.pair("Diluted EPS", QUARTER, f"{a.currency}/share")
    if quarterly and quarterly[0].value > 0:
        growth = quarterly[1].value / quarterly[0].value - 1
        text = f"For the quarter ended {day(quarterly[1].period.end)}, revenue changed {pct(growth, signed=True)}"
        references = list(quarterly)
        if earnings and earnings[0].value > 0 and a.compatible(*quarterly, *earnings) and (
                [p.period.end for p in quarterly] == [p.period.end for p in earnings]):
            text += f" and diluted EPS changed {_change(earnings[0].value, earnings[1].value)}"
            references.extend(earnings)
        text += " year over year."
        annual = a.pair("Revenue")
        if annual and annual[0].value > 0 and a.compatible(*quarterly, *annual) and (
                0 <= (quarterly[1].period.end - annual[1].period.end).days <= 365):
            year = annual[1].value / annual[0].value - 1
            if abs(growth - year) > GROWTH_GAP:
                word = "above" if growth > year else "below"
                text += (f" Quarterly revenue growth was {word} the {pct(year, signed=True)} annual rate "
                         f"to {day(annual[1].period.end)}. The data do not show why.")
                references.extend(annual)
        yield _insight("quarterly_growth", "fundamental", 2, "Latest quarter", text, references, growth, "fraction")

    names = ["Gross margin", "Operating margin", "Net margin"]
    margins = [a.pair(name, unit="fraction") for name in names]
    if all(margins):
        points = [p for pair in margins for p in pair]
        if a.compatible(*points) and len({p.period.end for p in points}) == 2:
            changes = [(new.value - old.value) * 100 for old, new in margins]
            values = [f"{name.lower()} {v:+.2f} pp".replace("-", "−") for name, v in zip(names, changes)]
            text = (f"Annual margins changed from {day(points[0].period.end)} to {day(points[1].period.end)}"
                    f" ({', '.join(values)}).")
            if changes[1] <= 0 < changes[2]:
                text += " The improvement came below the operating line. The data do not show why."
            yield _insight("margins", "fundamental", 3, "Profit margins", text, points)

    ebit = a.get(ANNUAL, "EBIT")
    operating = a.get(ANNUAL, "Operating income")
    if a.compatible(ebit, operating) and ebit.value != operating.value:
        gap = ebit.value - operating.value
        yield _insight("operating_profit", "fundamental", 19, "Operating income and EBIT",
                       f"Earnings before interest and tax differed from operating income by {_signed(gap, a.currency)} "
                       f"for the year ended {day(ebit.period.end)}. The statements do not explain the difference.",
                       [ebit, operating], gap, a.currency)


def _precision(point):
    # Half a displayed unit for values explicitly recorded to 0.01 lakh crore.
    return D("5000000000") if point.unit == "INR" and point.original_unit == "lakh crore" else D(0)


def _cash(a):
    c = a.currency
    fcf = a.pair("Free cash flow")
    ocf = a.pair("Operating cash flow")
    spending = a.pair("Capital expenditure")
    if fcf and ocf and spending and a.compatible(*fcf, *ocf, *spending) and all(
        f.period.end == o.period.end == cap.period.end and
        abs(f.value - o.value + abs(cap.value)) <= sum(map(_precision, (f, o, cap)))
        for f, o, cap in zip(fcf, ocf, spending)
    ):
        change = fcf[1].value - fcf[0].value
        operations = ocf[1].value - ocf[0].value
        savings = abs(spending[0].value) - abs(spending[1].value)
        text = (f"Free cash flow changed by {_signed(change, c)} between the years ended "
                f"{day(fcf[0].period.end)} and {day(fcf[1].period.end)}. Operating cash flow changed by "
                f"{_signed(operations, c)} and capital spending by {_signed(-savings, c)}.")
        rounding = sum(map(_precision, (*ocf, *spending, *fcf)))
        if rounding:
            text += " The components are rounded."
            if change > 0 and savings - sum(map(_precision, spending)) > (change + sum(map(_precision, fcf))) / 2:
                text += " Lower spending accounted for more than half the increase."
        elif change > 0 and savings > 0:
            text += f" Lower spending accounted for {pct(savings / change)} of the increase."
        yield _insight("fcf_bridge", "fundamental", 4, "Free cash flow", text,
                       [*fcf, *ocf, *spending], change, c)
    current = a.get(ANNUAL, "Free cash flow")
    cap = a.get(QUOTE, "Market capitalization")
    if current and cap and cap.value > 0 and 0 <= (cap.period.end - current.period.end).days <= 475:
        rate = current.value / cap.value
        yield _insight("fcf_yield", "valuation", 10, "Free cash flow yield",
                       f"Free cash flow for the year ended {day(current.period.end)} was {pct(rate)} of "
                       f"market capitalization on {day(cap.period.end)}. Future cash flows can differ.",
                       [current, cap], rate, "fraction")


def _reconcile(a):
    for name, key in (("Revenue", "revenue_reconciliation"), ("Net income", "income_reconciliation")):
        year = a.get(ANNUAL, name)
        if not year:
            continue
        end = year.period.end
        starts = [d for d in a.ends[ANNUAL] if 350 <= (end - d).days <= 380]
        if year.period.start:
            opening = year.period.start - timedelta(days=1)
        elif len(starts) == 1:
            opening = starts[0]
        else:
            continue
        dates = sorted(d for d in a.ends[QUARTER] if opening < d <= end)
        if len(dates) != 4 or dates[-1] != end:
            continue
        quarters = [a.get(QUARTER, name, d) for d in dates]
        if not a.compatible(year, *quarters):
            continue
        if any(not 80 <= (q.period.end - prior).days <= 105 or
               (q.period.start and (q.period.start - prior).days != 1)
               for prior, q in zip([opening, *dates], quarters)):
            continue
        delta = sum(p.value for p in quarters) - year.value
        if delta:
            text = (f"The four quarters of {name.lower()} differed from the year ended {day(end)} by "
                    f"{_signed(delta, a.currency)}. Rounding, revisions or a data issue could explain the difference.")
            yield _insight(key, "fundamental", 11, f"{name} reconciliation", text, [year, *quarters],
                           delta, a.currency)


def _leverage(a, label):
    debt, cash = (a.get(label, n) for n in ("Total debt", "Cash and equivalents"))
    if not a.compatible(debt, cash) or min(debt.value, cash.value) < 0:
        return
    net = debt.value - cash.value
    stated = a.get(label, "Net debt")
    if stated and abs(stated.value - net) > sum(map(_precision, (debt, cash, stated))):
        return
    references = [debt, cash]
    if stated and stated.value != net:
        references.append(stated)
        net = stated.value
    end = debt.period.end
    caption = "Year" if label == ANNUAL else "Quarter"
    c = a.currency
    levels = [debt.value, cash.value, net]
    displays = [money(v, c) for v in levels]
    comparison = ""
    for low, high in ([(80, 105), (350, 380)] if label == QUARTER else [(350, 380)]):
        previous = [d for d in a.ends[label] if low <= (end - d).days <= high]
        if len(previous) != 1:
            continue
        prior = previous[0]
        prev_debt, prev_cash = (a.get(label, name, prior) for name in ("Total debt", "Cash and equivalents"))
        if not a.compatible(debt, cash, prev_debt, prev_cash) or min(prev_debt.value, prev_cash.value) < 0:
            continue
        references.extend([prev_debt, prev_cash])
        comparison = f", changes since {day(prior)}"
        for i, old in enumerate([prev_debt.value, prev_cash.value, prev_debt.value - prev_cash.value]):
            delta = _change(old, levels[i]) if levels[i] >= 0 else None
            displays[i] += f" ({delta or _signed(levels[i] - old, c)})"
        break
    text = (f"At {day(end)}, gross debt was {displays[0]}, cash was {displays[1]} "
            f"and net debt was {displays[2]}{comparison}.")
    yield _insight(label + "_leverage", "risk", 5 if label == ANNUAL else 7,
                   caption + " end debt and cash", text, references, net, c)

    measures = []
    references = [debt, cash] + ([stated] if stated and stated.value != debt.value - cash.value else [])
    if debt.value:
        measures.append(f"cash covered {pct(cash.value / debt.value)} of gross debt")
    ebitda = a.get(label, "EBITDA")
    if a.compatible(debt, ebitda) and ebitda.value > 0:
        measures.append(f"net debt was {multiple(net / ebitda.value)} the {caption.lower()}’s EBITDA")
        references.append(ebitda)
    else:
        ratio = a.get(label, "Net debt / EBITDA", unit="x")
        if a.compatible(debt, ratio) and ratio.operands.get("net debt") == net and ratio.operands.get("EBITDA", 0) > 0:
            measures.append(f"net debt was {multiple(ratio.value)} the {caption.lower()}’s EBITDA")
            references.append(ratio)
    ebit = a.get(label, "EBIT")
    interest = a.get(label, "Interest expense")
    if a.compatible(debt, ebit, interest) and interest.value > 0:
        coverage = ebit.value / interest.value
        measures.append(f"interest coverage was {multiple(coverage)}")
        references.extend([ebit, interest])
        if label == ANNUAL and coverage < 2:
            grade = "high" if coverage < 1 else "moderate"
            measures.append(f"interest servicing pressure was {grade} under the coverage screen")
    else:
        cover = a.get(label, "Interest coverage", unit="x")
        if a.compatible(debt, cover):
            measures.append(f"interest coverage was {multiple(cover.value)}")
            references.append(cover)
    if measures:
        text = f"For the {caption.lower()} ended {day(end)}, " + ", ".join(measures) + "."
        yield _insight(label + "_coverage", "risk", 8 if label == ANNUAL else 9,
                       caption + " debt coverage", text, references)


def _valuation(a, closes):
    book = a.get(QUOTE, "Price / book", unit="x")
    equity = a.get(ANNUAL, "Stockholders equity")
    income = a.get(ANNUAL, "Net income")
    if (book and book.value > 0 and a.compatible(equity, income) and equity.value > 0
            and 0 <= (book.period.end - income.period.end).days <= 475):
        references = [income, equity, book]
        denominator = equity.value
        basis = "year-end"
        pair = a.pair("Stockholders equity")
        if pair and pair[0].value > 0:
            references.append(pair[0])
            basis = "average"
            denominator = (equity.value + pair[0].value) / 2
        rate = income.value / denominator
        text = (f"The year ended {day(income.period.end)} produced a {pct(rate)} return on {basis} equity. "
                f"The {multiple(book.value)} price to book ratio on {day(book.period.end)} alone "
                "cannot establish whether that return will persist.")
        yield _insight("book_return", "valuation", 12, "Book value and profitability",
                       text, references, rate, "fraction")

    trailing = a.get(QUOTE, "Trailing P/E", unit="x")
    forward = a.get(QUOTE, "Forward P/E", unit="x")
    if (a.compatible(trailing, forward) and trailing.evidence_id == forward.evidence_id
            and min(trailing.value, forward.value) > 0):
        text = (f"On {day(trailing.period.end)}, shares traded at {multiple(trailing.value)} trailing earnings "
                f"and {multiple(forward.value)} forecast earnings. "
                "If earnings fall short of forecasts, the same share price implies a higher forward multiple.")
        yield _insight("earnings_basis", "valuation", 13, "Reported and forecast earnings",
                       text, [trailing, forward])

    if not closes:
        return
    start, last = closes
    eps = []
    for end in a.ends[ANNUAL]:
        p = a.get(ANNUAL, "Diluted EPS", end, f"{a.currency}/share")
        if not p or not 0 <= (start.period.end - end).days <= 475:
            continue
        source = a.source(p)
        published = source.published_on or (source.published_at.date() if source.published_at else None)
        if published and end <= published < start.period.end:
            eps.append(p)
    quote = a.get(QUOTE, "Quote price")
    trailing = a.get(QUOTE, "Trailing EPS", unit=f"{a.currency}/share")
    if (not eps or not quote or not trailing or min(quote.value, trailing.value) <= 0
            or quote.evidence_id != trailing.evidence_id or quote.period.end < last.period.end):
        return
    previous = max(eps, key=lambda p: p.period.end)
    if previous.value <= 0:
        return
    old, current = start.value / previous.value, quote.value / trailing.value
    text = (f"The {day(start.period.end)} close was {multiple(old)} diluted earnings for the year ended "
            f"{day(previous.period.end)}, published before that close. The {day(quote.period.end)} quote "
            f"was {multiple(current)} trailing earnings. The earnings periods differ.")
    yield _insight("multiple_change", "valuation", 13, "Illustrative earnings multiples",
                   text, [start, previous, quote, trailing], current - old, "x")


def _recent_trend(a, closes, bars):
    """A missing older session must not erase a complete, independently verifiable recent window."""
    close = closes[-1]
    supplied = a.get("daily", "20-session SMA", close.period.end)
    if "20-session SMA" in a.rows["daily", close.period.end] and not supplied:
        return
    mean = verified_sma20(bars, a.exchange, close.period.end, supplied.value if supplied else None)
    if mean is None:
        return
    difference = close.value / mean - 1
    position = f"{pct(abs(difference))} {'above' if difference > 0 else 'below'}" if difference else "at"
    text = (f"The {day(close.period.end)} close of {money(close.value, a.currency, True)} was {position} "
            f"the 20-session average of {money(mean, a.currency, True)}. "
            "The comparison describes recent trading and cannot establish a longer-term direction.")
    yield _insight("recent_trend", "technical", 13, "Price versus trend", text,
                   [close, supplied] if supplied else [close], difference, "fraction")


def _participation(a, closes, bars):
    """Compare non-overlapping volume windows and price returns with explicit denominators."""
    last = closes[-1]
    window = bars[-20:]
    # The caller has already checked the final 20 sessions. A 20-session
    # return additionally requires the close immediately preceding them.
    short = last.value / window[-6].close - 1
    text = (f"Over the five sessions after {day(window[-6].date)}, the price changed "
            f"{pct(short, signed=True)} through {day(last.period.end)}.")
    if len(bars) >= 21 and verified_sma20(bars[:-1], a.exchange, window[-2].date) is not None:
        longer = last.value / bars[-21].close - 1
        text += (f" The 20-session change from {day(bars[-21].date)} was {pct(longer, signed=True)}.")
        if short * longer < 0:
            text += " The latest week moved against the longer trend."
        elif longer and short and abs(short) < abs(longer):
            text += " Most of the move occurred before the last five sessions." if (
                abs(last.value - window[-6].close) * 2 < abs(last.value - bars[-21].close)
            ) else ""
    yield _insight("session_returns", "technical", 14, "Short-term direction", text, closes, short, "fraction")
    if any(b.volume is None or b.volume <= 0 for b in window):
        return
    prior = sum(b.volume for b in window[:-5]) / 15
    recent = sum(b.volume for b in window[-5:]) / 5
    change = recent / prior - 1
    text = (f"Average daily volume changed {pct(change, signed=True)} in the last five sessions "
            f"versus the preceding 15, from {prior:,.0f} to {recent:,.0f} shares.")
    if short and change:
        direction = "decline" if short < 0 else "advance"
        activity = "lighter" if change < 0 else "heavier"
        text += f" The five-session {direction} came on {activity} trading."
    yield _insight("session_volume", "technical", 15, "Trading activity", text, closes, change, "fraction")


def _path(a, closes, version):
    if not closes:
        return
    first, last = closes
    bars = a.sources[first.evidence_id].price_bars
    if (len(bars) < 2 or (first.period.end, first.value) != (bars[0].date, bars[0].close)
            or (last.period.end, last.value) != (bars[-1].date, bars[-1].close)
            or any(abs(b.close.adjusted()) > 24 or session_for(a.exchange, b.date).status == "closed" for b in bars)):
        return
    if version >= 2 and (version == 2 or (a.cutoff - last.period.end).days <= 7):
        for trend in _recent_trend(a, closes, bars):
            yield trend
            if version >= 3:
                yield from _participation(a, closes, bars)
    running = peak = trough = bars[0]
    decline = D(0)
    for bar in bars[1:]:
        if bar.close > running.close:
            running = bar
        delta = bar.close / running.close - 1
        if delta < decline:
            peak, trough, decline = running, bar, delta
    if decline < 0:
        current = last.value / peak.close - 1
        recovered = any(b.date > trough.date and b.close >= peak.close for b in bars)
        position = f"{pct(abs(current))} {'below' if current < 0 else 'above'}" if current else "at"
        text = (f"The price fell {pct(-decline)} from {money(peak.close, a.currency, True)} on {day(peak.date)} "
                f"to {money(trough.close, a.currency, True)} on {day(trough.date)}. "
                f"The price {'regained' if recovered else 'had not regained'} that peak "
                f"and closed {position} it on {day(last.period.end)}.")
        yield _insight("drawdown", "risk", 6, "Largest peak to trough decline", text, closes, decline, "fraction")
    if len(bars) <= 21 or (last.period.end - first.period.end).days > 730:
        return
    dates = {b.date for b in bars}
    for offset in range((last.period.end - first.period.end).days + 1):
        date = first.period.end + timedelta(days=offset)
        session = session_for(a.exchange, date)
        if session.status == "unconfirmed" or (session.status == "open") != (date in dates):
            return
    prices = [b.close for b in bars]
    recent, full = volatility(prices, 20), volatility(prices, len(prices) - 1)
    if recent is not None and full is not None:
        text = (f"Annualized volatility was {pct(recent)} over the last 20 sessions to {day(last.period.end)}, "
                f"compared with {pct(full)} for the full period from {day(first.period.end)}.")
        yield _insight("volatility", "technical", 14, "Volatility over time", text, closes, D(str(full)), "fraction")


def _rsi(a):
    for unit in ("0–100", "0-100"):
        p = a.get("daily", "14-session RSI", unit=unit)
        if not p or not 0 <= p.value <= 100:
            continue
        if p.value < 30:
            context = "below the conventional oversold threshold of 30"
        elif 30 < p.value <= 35:
            context = "just above the conventional oversold threshold of 30"
        elif p.value > 70:
            context = "above the conventional overbought threshold of 70"
        else:
            context = "within the conventional 30–70 band"
        text = f"The 14-session relative strength index was {p.value:.1f} on {day(p.period.end)}, {context}."
        yield _insight("rsi", "technical", 15, "Momentum", text, [p], p.value, p.unit)
        return


def derive(report: FinalReport, *, version: int = 3) -> list[DerivedInsight]:
    """Calculate only what can be shown from available, compatible observations."""
    a = _Inputs(report)
    closes = a.closes()
    results = [
        *_performance(a, closes), *_cash(a), *_reconcile(a),
        *_leverage(a, ANNUAL), *_leverage(a, QUARTER),
        *_valuation(a, closes), *_path(a, closes, version), *_rsi(a),
    ]
    return sorted(results, key=lambda item: item.priority)
