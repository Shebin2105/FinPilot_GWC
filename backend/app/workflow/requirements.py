"""Build a scoped checklist and score it from eligible observations."""
import re
from collections import defaultdict

from app.agents.observed_findings import mentions_company
from app.models.evidence import Evidence
from app.tools.price_models import ranges
from app.tools.technical_indicators import verified_sma20
from app.workflow.sectors import named, profile
from app.workflow.technical_scope import technical_scope
from app.models.schemas import (
    EvidenceConflict, EvidenceRequirement, ObjectiveResult, ReportMetric, ResearchBrief, Specialist,
)


def is_bank(brief: ResearchBrief) -> bool:
    """Provider classification only. Financial services also includes insurers and brokers."""
    return bool(re.fullmatch(r"banks?(?:\s*[-–]\s*(?:diversified|regional|private sector|public sector))?|"
                             r"(?:regional|diversified|commercial|private sector|public sector) banks?|banking",
                             (brief.industry or "").strip(), re.I))


def checklist(query: str, brief: ResearchBrief, roles: set[Specialist]) -> list[EvidenceRequirement]:
    text = query.casefold()
    scope = technical_scope(query)
    broad = bool(re.search(r"\b(comprehensive|full research|deep dive|all five|overall)\b", text)
                 or len(roles) == 5 and re.search(r"financial performance|fundamentals", text))
    banking = is_bank(brief)
    sector = profile(brief)
    targeted = [m for m in sector.metrics if named(text, m)] if sector and not banking else []
    bank_review = banking and (broad or len(roles) == 5 or bool(re.search(
        r"\b(?:fundamentals?|financial performance|banking|asset quality|bank metrics)\b", text
    )))
    quarter = bool(re.search(r"\b(quarter(?:ly|s)?|interim|q[1-4])\b", text))
    sequential = bool(re.search(r"\b(qoq|quarter.over.quarter|prior.quarter)\b", text))
    quarter = quarter or sequential
    growth = sequential or bool(re.search(r"\b(growth|yoy|compare|change|trend|year.over.year)\b", text))
    result = []

    def need(role, name, freq, labels, basis, source, periods=1, essential=True):
        if role in roles:
            result.append(EvidenceRequirement(
                owner=role, objective=name, frequency=freq, metrics=labels, basis=basis, source_types=[source],
                minimum_periods=periods, ticker=brief.ticker, cutoff=brief.as_of, essential=essential,
                comparison=("prior_quarter" if sequential and freq == "quarterly" else "prior_year")
                if freq in {"quarterly", "annual"} and periods > 1 else None,
            ))

    if "fundamental" in roles:
        specific = [label for pattern, label in (
            (r"revenue|sales", "Revenue"), (r"earnings(?! per share)|net income", "Net income"),
            (r"operating cash flow", "Operating cash flow"), (r"free cash flow", "Free cash flow"),
            (r"gross margin", "Gross margin"), (r"net margin", "Net margin"),
            (r"operating margin", "Operating margin"), (r"total assets", "Total assets"),
            (r"\beps\b|earnings per share", "Diluted EPS"), (r"gross profit", "Gross profit"),
            (r"operating income", "Operating income"), (r"\bcapex\b|capital expenditure", "Capital expenditure"),
            (r"\bebitda\b", "EBITDA"),
        ) if re.search(pattern, text)]
        if banking:
            for pattern, metric in ((r"\bnii\b|net interest income", "Net interest income"),
                                    (r"\bnim\b|net interest margin", "Net interest margin"),
                                    (r"\bcasa\b", "CASA ratio"), (r"\bdeposits?\b", "Deposits"),
                                    (r"\badvances\b", "Advances")):
                if re.search(pattern, text):
                    specific.append(metric)
        defaults = ["Net interest income", "Net income"] if banking else ["Revenue", "Net income"]
        metrics = list(dict.fromkeys([*defaults, *specific])) if broad or not specific else specific
        general = broad or bool(specific) or "financial performance" in scope.text or not (targeted or re.search(r"profitability|segment|asset quality|gnpa|nnpa|cet1", text))
        if general and (not quarter or broad or "annual" in text):
            need("fundamental", "Annual performance", "annual", metrics,
                 "Comparable fiscal years", "financial statements", 2 if growth or broad else 1)
        if general and (quarter or broad):
            need("fundamental", "Quarterly performance", "quarterly", metrics,
                 "Standalone quarter" + (" and preceding quarter" if sequential else
                                         " and prior-year quarter" if growth else ""), "financial statements",
                 2 if growth else 1)
        if bank_review:
            freq = "annual" if "annual" in text and not quarter else "quarterly"
            need("fundamental", "Lending profitability", freq, ["Net interest margin"],
                 "Reported interest margin", "issuer results")
            need("fundamental", "Funding and lending", freq, ["Deposits", "Advances", "CASA ratio"],
                 "Same reporting basis", "issuer results")
        if broad and not banking:
            need("fundamental", "Cash generation and balance sheet", "annual",
                 ["Operating cash flow", "Total assets"], "Same fiscal year", "financial statements")
    if sector and not banking and "fundamental" in roles:
        for metric in sector.metrics:
            explicit = metric in targeted
            if metric in specific:
                continue
            if explicit or broad or len(roles) == 5:
                need("fundamental", f"{sector.name} · {metric}", "quarterly" if quarter else "annual",
                     [metric], "Issuer-reported " + metric, "company investor relations", essential=explicit)
    if re.search(r"profitability|segment|business mix", text) and not banking:
        need("fundamental", "Segment profitability", "event", ["Segment operating income"],
             "Dated segment results", "company investor relations", essential="segment" in text)
        if "profitability" in text:
            for frequency in ("annual", "quarterly"):
                need("fundamental", "Operating profitability", frequency, ["Operating margin"],
                     "Operating margin", "financial statements", essential=frequency == ("quarterly" if quarter else "annual"))
            need("fundamental", "Reinvestment", "annual", ["Capital expenditure"],
                 "Capital spending", "financial statements", essential=False)
    need("technical", "Trading history", "daily", ["Unadjusted closing price"],
         "Distinct unadjusted sessions", "price history", 20)
    if scope.trend:
        need("technical", "Price trend", "daily", ["20-session SMA"],
             "Recent closing prices against their 20-session average", "daily indicators")
    if scope.comparison:
        need("technical", "Relative performance", "daily", ["Relative price return"],
             "Same-window stock and index returns", "matched market index")
    if re.search(r"\bbeta\b", scope.text):
        need("technical", "Benchmark exposure", "daily", ["Beta"], "Aligned market returns", "daily indicators")
    if broad or re.search(r"\b(rsi|macd|technical|momentum)\b", scope.text):
        labels = [m for k, m in (("rsi", "14-session RSI"), ("macd", "MACD histogram")) if k in text]
        need("technical", "Momentum", "daily", labels or ["14-session RSI", "MACD histogram"],
             "Session indicators", "daily indicators")
    need("news", "Dated company developments", "event", [], "Company-specific published item", "dated publication")
    if bank_review or banking and re.search(r"price.to.book|p/b", text):
        need("valuation", "Bank valuation", "snapshot", ["Price / book"], "Dated price to book", "quote")
    relative = bool(re.search(r"\b(?:cheap|expensive|overpriced|underpriced|overvalued|undervalued|fairly valued)\b", text))
    if relative:
        need("valuation", "Matched benchmark", "snapshot",
             [f"{prefix} · {basis}" for prefix in ("Peer median", "5-year median")
              for basis in ("Trailing P/E", "Forward P/E", "Price / book")],
             "Industry peers or a comparable five-year history", "valuation_benchmarks")
        need("valuation", "Current share price", "snapshot", ["Quote price"], "Dated share price", "quote")
    for pattern, label in ((r"\bpeg\b", "PEG"), (r"\b(?:forward|fwd)[ -]*p/?e\b", "Forward P/E"),
                           (r"\btrailing p/?e\b", "Trailing P/E"), (r"\bp/?b\b|price.to.book", "Price / book")):
        if re.search(pattern, text) and not (banking and label == "Price / book"):
            need("valuation", label, "snapshot", [label], "Dated " + label, "quote")
    for pattern, name, prefix in ((r"\bpeers?\b", "Industry comparison", "Peer median"),
                                  (r"\b(?:5.year|five.year|historical) (?:median|multiple|p/?e|p/?b)", "Historical comparison", "5-year median")):
        if re.search(pattern, text):
            labels = ["Forward P/E"] if re.search(r"(?:forward|fwd) p/?e", text) else (
                ["Price / book"] if re.search(r"\bp/?b\b|price.to.book", text) else ["Trailing P/E", "Price / book"])
            need("valuation", name, "snapshot", [f"{prefix} · {m}" for m in labels],
                 "Matched comparison multiples", "valuation_benchmarks")
    if broad or not re.search(r"fair value|intrinsic|dcf|ddm|dividend discount", text):
        need("valuation", "Valuation context", "snapshot",
             ["Trailing P/E", "Forward P/E", "PEG", "Trailing P/S", "Price / book", "EV/EBITDA", "pe"],
             "At least one dated multiple", "quote")
    if re.search(r"\bdcf\b|fair value|intrinsic value|discounted cash flow", text):
        need("valuation", "Intrinsic value scenario", "scenario",
             ["DCF"] if re.search(r"dcf|discounted cash flow", text) else ["DCF", "DDM"],
             "Comparable annual cash flows or dividends and explicit sensitivity assumptions", "calculator")
    if re.search(r"\bddm\b|dividend discount", text):
        need("valuation", "Dividend discount", "scenario", ["DDM"],
             "Three annual common dividend payments with earnings coverage and share counts", "calculator")
    general_risk = bool(re.search(r"\b(material risks|risk assessment|risk profile)\b", text))
    if banking and (bank_review or general_risk or re.search(r"\b(?:gnpa|nnpa|npa|cet1|asset quality|capital adequacy)\b", text)):
        owner = "risk" if "risk" in roles else "fundamental"
        freq = "annual" if "annual" in text and not quarter else "quarterly"
        need(owner, "Asset quality", freq, ["Gross NPA ratio", "Net NPA ratio"],
             "Gross and net ratios on the same basis", "issuer results")
        need(owner, "Capital buffer", freq, ["CET1 ratio"], "Reported capital ratio", "issuer results")
    if ((broad or general_risk) and not banking) or re.search(r"\bleverage|financial risk|debt\b", text):
        need("risk", "Financial exposure", "quarterly" if quarter and not broad else "annual",
             ["Total debt"], "Period-end liabilities", "financial statements")
    for pattern, label in (("liquidity|current ratio", "Current ratio"), ("interest coverage", "Interest coverage")):
        if re.search(pattern, text):
            need("risk", label, "quarterly" if quarter else "annual", [label],
                 "Fiscal coverage and liquidity", "financial statements")
    if broad or general_risk or "refinanc" in text:
        need("risk", "Refinancing", "annual", ["Current debt", "Cash and equivalents"],
             "Near-term debt and cash", "financial statements", essential="refinanc" in text)
    if "earnings variability" in text:
        need("risk", "Earnings variability", "annual", ["Net income"],
             "Three comparable fiscal years", "financial statements", periods=3)
    if broad or general_risk or re.search(r"market risk|volatility|drawdown|downside deviation|value at risk|var\b|expected shortfall|beta", text):
        for pattern, metric in ((r"\bvar\b|value at risk", "Historical VaR (1 day, 95%)"),
                                ("expected shortfall", "Expected shortfall (1 day, 95%)"), ("beta", "Beta")):
            if (broad or general_risk or re.search(pattern, text)) and not (metric == "Beta" and any("Beta" in r.metrics for r in result)):
                need("risk", metric, "daily", [metric], "Confirmed returns", "daily indicators",
                     essential=bool(re.search(pattern, text)))
        requested = [label for word, label in (("volatility", "Annualized volatility"),
                     ("drawdown", "Maximum drawdown"), ("downside deviation", "Annualized downside deviation"))
                     if word in text]
        if requested or broad or general_risk or "market risk" in text:
            need("risk", "Market risk", "daily", requested or ["Maximum drawdown"],
             "Confirmed returns and price history", "daily indicators")
    for pattern, topic in (
        (r"\b(competition|competitive position|market share)\b", "Competitive position"),
        (r"\bregulatory (risk|risks|exposure)\b", "Regulatory exposure"),
        (r"\boperational (risk|risks|exposure)\b", "Operational exposure"),
        (r"\b(business risks?|customer concentration)\b", "Business exposure"),
    ):
        if re.search(pattern, text):
            need("risk" if "risk" in roles else "fundamental", topic, "event", [topic],
                 "Dated company disclosure addressing " + topic.lower(), "issuer disclosure")
    if re.search(r"\b(outlook|forecast|projection)\b", text):
        need("valuation" if "valuation" in roles else "fundamental", "Forward outlook", "scenario",
             ["Forward estimates"], "Dated guidance or supported projections", "issuer guidance")
    for req in result:
        if req.frequency in {"annual", "quarterly"}:
            preferred = ["company investor relations"]
            if brief.currency == "USD":
                preferred.append("SEC EDGAR")
            req.source_types = list(dict.fromkeys([*preferred, *req.source_types]))
        if req.frequency == "event":
            req.source_types = ["company investor relations", "dated reporting"]
    return sorted(result, key=lambda r: not r.essential)


def assess(brief: ResearchBrief, evidence: list[Evidence], conflicts: list[EvidenceConflict],
           metrics: list[ReportMetric] | None = None, *, published_models: dict[str, set[str]] | None = None) -> list[ObjectiveResult]:
    """When publishing, count only observations which survived the material checks."""
    valid = [e for e in evidence if e.available_by(brief.as_of) and e.source.listing in (None, brief.ticker)]
    disputed = {eid for c in conflicts for eid in c.evidence_ids}
    points = defaultdict(list)
    if metrics is not None:
        for metric in metrics:
            points[metric.evidence_id].append(metric)
    results = []
    for req in brief.checklist:
        refs = set()
        if req.frequency == "scenario" and set(req.metrics) & {"DCF", "DDM"}:
            if published_models is None:
                for band in ranges(brief, valid, conflicts, metrics):
                    if band.method in req.metrics:
                        refs.update(band.evidence_ids)
            else:
                for method in req.metrics:
                    refs.update(published_models.get(method, set()))
        periods = defaultdict(set)
        period_ids = defaultdict(set)
        days = set()
        for e in valid:
            eid = e.evidence_id
            if req.frequency == "event":
                if e.event and e.event.authority in {"commentary", "speculation"}:
                    continue
                if req.metrics:
                    patterns = {
                        "Competitive position": "competit|market share",
                        "Regulatory exposure": "regulat|antitrust|compliance",
                        "Operational exposure": "supply chain|operations|disruption",
                        "Business exposure": "concentration|dependence|business risk",
                        "Segment operating income": "segment.*operating (income|profit)",
                    }
                    if not (e.source.listing == brief.ticker and "investor relations" in e.source.name.lower()
                            and re.search(patterns.get(req.objective, r"(?!)"), e.observation, re.I)):
                        continue
                publication = e.source.published_at.date() if e.source.published_at else e.source.published_on
                if (publication and 0 <= (req.cutoff - publication).days <= (155 if req.metrics else 90)
                        and e.source.url and not e.observations
                        and mentions_company(e.observation, brief.company, brief.ticker)):
                    refs.add(eid)
                continue
            eligible = points[eid] if metrics is not None else e.observations
            if req.metrics == ["Unadjusted closing price"]:
                confirmed = [p for p in eligible if p.metric in req.metrics and p.period
                             and p.period.end <= req.cutoff and p.price_basis == "session_close"
                             and (not brief.currency or p.unit == brief.currency)]
                if confirmed:
                    days.update(p.period.end for p in confirmed)
                    days.update(b.date for b in e.price_bars if b.date <= req.cutoff)
                    refs.add(eid)
                continue
            for point in eligible:
                label = point.metric
                if is_bank(brief) and req.objective in {"Lending profitability", "Funding and lending"}:
                    label = {"Net interest margin (interest earning assets)": "Net interest margin",
                             "Gross advances": "Advances"}.get(label, label)
                if label not in req.metrics:
                    continue
                if req.frequency == "scenario":
                    if getattr(point, "kind", None) == "scenario" and any(
                        a in {"cash_flow_basis=fcfe", "cash_flow_basis=fcff"} for a in e.assumptions
                    ):
                        refs.add(eid)
                    continue
                if not point.period or point.period.end > req.cutoff:
                    continue
                if req.frequency == "snapshot":
                    if (req.cutoff - point.period.end).days <= (155 if label.startswith("5-year median") else 7):
                        refs.add(eid)
                    continue
                if point.period.label != req.frequency:
                    continue
                if label == "20-session SMA":
                    if (not brief.currency or point.unit != brief.currency
                            or verified_sma20(e.price_bars, brief.exchange, point.period.end, point.value) is None
                            or point.period.start != e.price_bars[-20].date):
                        continue
                if (brief.currency and re.fullmatch("[A-Z]{3}(/share)?", point.unit)
                        and point.unit.partition("/")[0] != brief.currency):
                    continue
                refs.add(eid)
                key = (point.period.end, e.source.reporting_basis)
                periods[key].add(label)
                period_ids[key].add(eid)
        complete = sorted({day for (day, _), found in periods.items() if found >= set(req.metrics)})
        satisfied = len(complete) >= req.minimum_periods
        if req.frequency in {"event", "scenario", "snapshot"}:
            satisfied = bool(refs)
        elif req.metrics == ["Unadjusted closing price"]:
            satisfied = len(days) >= req.minimum_periods and (req.cutoff - max(days)).days <= 7
        elif req.frequency in {"annual", "quarterly"} and complete:
            fresh = (req.cutoff - complete[-1]).days <= (155 if req.frequency == "quarterly" else 475)
            low, high = req.comparison_days
            candidates = [key for key, fields in periods.items()
                          if key[0] == complete[-1] and fields >= set(req.metrics)]
            pairs = [(day, basis) for day in complete[:-1] for _, basis in candidates
                     if low <= (complete[-1] - day).days <= high
                     and periods.get((day, basis), set()) >= set(req.metrics)]
            satisfied = fresh and (req.minimum_periods == 1 or bool(pairs))
            if req.minimum_periods == 3:
                triples = [(older, middle, basis) for middle, basis in pairs for older in complete
                           if 350 <= (middle-older).days <= 380 and 350 <= (complete[-1]-middle).days <= 380
                           and periods.get((older, basis), set()) >= set(req.metrics)]
                satisfied = fresh and bool(triples)
                pairs = [(d, basis) for a, b, basis in triples for d in (a,b)]
            if satisfied:
                matched = candidates
                if req.minimum_periods > 1:
                    matched = pairs + [(complete[-1], basis) for _, basis in pairs]
                refs = set().union(*(period_ids[key] for key in matched))
        elif req.frequency == "daily" and complete:
            satisfied = satisfied and (req.cutoff - complete[-1]).days <= 7
        if refs & disputed:
            status, reason = "disputed", "Sources disagree. Resolve the conflict before using this result."
        elif satisfied:
            status, reason = "supported", req.basis
        else:
            status = "partial" if refs else "unavailable"
            reason = f"Insufficient eligible evidence for {req.basis.lower()}."
        results.append(ObjectiveResult(requirement=req, status=status, reason=reason, evidence_ids=sorted(refs)))
    return results
