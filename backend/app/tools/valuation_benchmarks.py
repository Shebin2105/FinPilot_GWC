"""Bounded like-for-like multiple screens for a verified listing."""
from datetime import date, datetime, timedelta
import json
from pathlib import Path
from decimal import Decimal
import re
from statistics import median

from app.workflow.sectors import profile
from app.models.evidence import Evidence, FinancialObservation, FinancialPeriod, Source
from app.tools.contracts import as_tool
from app.tools.market_data import (
    Result, exchange_date, fetch, finnhub, finnhub_symbol, now, number, symbol, timestamp, yahoo, yf,
)
from app.tools.sessions import quote_status

PEERS = {"Trailing P/E": "trailingPE", "Forward P/E": "forwardPE", "Price / book": "priceToBook"}
HISTORY = {"Trailing P/E": "peTTM", "Price / book": "pb"}


def _point(name, inputs, day, method):
    return FinancialObservation(metric=name, value=median(inputs.values()), unit="x", operands=inputs,
                                period=FinancialPeriod(end=day, label="benchmark"), method=method)


def _history(result, payload, brief):
    if not isinstance(payload, dict) or payload.get("symbol") != brief.ticker:
        return
    series = payload.get("series")
    quarterly = series.get("quarterly") if isinstance(series, dict) else None
    if not isinstance(quarterly, dict):
        return
    points = []
    for label, key in HISTORY.items():
        rows = quarterly.get(key)
        if not isinstance(rows, list):
            continue
        values = {}
        disputed = set()
        for row in rows[:160]:
            try:
                day = date.fromisoformat(row["period"])
                value = number(row["v"])
            except (ValueError, TypeError, KeyError):
                continue
            if day > brief.as_of:
                continue
            if day in values and value != values[day]:
                disputed.add(day)
            values[day] = value
        dates = sorted(values)[-20:]
        if (len(dates) != 20 or (brief.as_of - dates[-1]).days > 155 or disputed.intersection(dates)
                or any(not 75 <= (b - a).days <= 110 for a, b in zip(dates, dates[1:]))
                or any(values[d] is None or values[d] <= 0 for d in dates)):
            continue
        inputs = {d.isoformat(): Decimal(str(values[d])) for d in dates}
        points.append(_point("5-year median · " + label, inputs, dates[-1],
                             "Median of 20 consecutive positive quarter-end multiples through " + str(dates[-1])))
    if points:
        source = Source(name="Finnhub", listing=brief.ticker, retrieved_at=now(),
                        url="https://finnhub.io/docs/api/company-basic-financials",
                        reference=f"{brief.ticker} · stock/metric · quarterly peTTM or pb")
        _record(result, brief, points, source, "Five-year quarter-end valuation history")


def _record(result, brief, points, source, description):
    result.record(dict(ticker=brief.ticker, provider=source.name,
                       multiples={p.metric: str(p.value) for p in points},
                       counts={p.metric: len(p.operands) for p in points}),
                  source, f"{brief.ticker} · {description}", observations=points)


def _industry(value):
    return re.sub(r"\s*[-–—]\s*", "—", (value or "").strip())


def _screen(brief):
    region = "in" if brief.currency == "INR" else "us"
    query = yf.EquityQuery("and", [
        yf.EquityQuery("eq", ["region", region]),
        yf.EquityQuery("eq", ["industry", _industry(brief.industry)]),
    ])
    return yf.screen(query, size=50, sortField="intradaymarketcap", sortAsc=False)


def _peers(result, payload, brief):
    rows = payload.get("quotes") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return
    # A matched cohort comes from a single industry-filtered response, including the issuer.
    eligible = {}
    suffix = next((s for s in (".NS", ".BO") if brief.ticker.endswith(s)), "")
    for row in rows[:50]:
        if not isinstance(row, dict) or row.get("quoteType") != "EQUITY" or row.get("currency") != brief.currency:
            continue
        if row.get("industry") and _industry(str(row["industry"])).lower() != _industry(brief.industry).lower():
            continue
        try:
            code = symbol(str(row.get("symbol") or ""))
        except ValueError:
            continue
        if suffix and not code.endswith(suffix):
            continue
        cap, price = number(row.get("marketCap")), number(row.get("regularMarketPrice"))
        stamp = timestamp(row.get("regularMarketTime"))
        zone = row.get("exchangeTimezoneName")
        if (not cap or cap <= 0 or not price or price <= 0 or not stamp
                or zone not in ({"Asia/Kolkata", "Asia/Calcutta"} if suffix else {"America/New_York"})
                or quote_status(row.get("fullExchangeName") or row.get("exchange"), zone, stamp, now()) not in {"close", "snapshot"}):
            continue
        day = exchange_date(stamp, zone)
        if day <= brief.as_of:
            eligible[code] = (cap, day, row)
    if brief.ticker not in eligible:
        return
    cap, day, issuer = eligible.pop(brief.ticker)
    matches = []
    seen = set()
    for code, (size, when, peer) in sorted(eligible.items(), key=lambda pair: abs(pair[1][0] - cap)):
        name = (peer.get("longName") or peer.get("shortName") or code).casefold().strip()
        if (when != day or not cap / 5 <= size <= cap * 5 or name in seen
                or name in {brief.company.casefold(), str(issuer.get("longName")).casefold()}):
            continue
        seen.add(name)
        matches.append((code, peer))
        if len(matches) == 7:
            break
    sector = profile(brief)
    if sector and sector.name in {"Banking", "NBFC"} and len(matches) >= 3:
        _bank_peers(result, brief, matches)
    points = []
    for label, field in PEERS.items():
        inputs = {code: Decimal(str(v)) for code, peer in matches
                  if (v := number(peer.get(field))) is not None and v > 0}
        if len(inputs) >= 3:
            points.append(_point("Peer median · " + label, inputs, day,
                                 f"Median of {len(inputs)} positive {brief.industry} multiples. "
                                 "Same market and session, 0.2–5 times issuer market cap, up to seven nearest sizes."))
    if points:
        source = yahoo(brief.ticker, "key-statistics/").model_copy(update={
            "reference": f"Yahoo industry screener · {brief.industry} · {day}",
            "related_urls": {code: yahoo(code, "key-statistics/").url for code, _ in matches},
        })
        _record(result, brief, points, source, "Industry peer multiples")


def _growth(result, brief):
    frame = fetch(result, "Yahoo growth estimates", lambda: yf.Ticker(brief.ticker).growth_estimates)
    if frame is None or not hasattr(frame, "columns") or "stockTrend" not in frame.columns:
        return
    if "+5y" not in frame.index:
        return
    value = number(frame.loc["+5y", "stockTrend"])
    if value is None or value <= -1:
        return
    point = FinancialObservation(metric="Estimated EPS growth (5y)", value=value, unit="fraction",
                                 period=FinancialPeriod(end=brief.as_of, label="estimate snapshot"),
                                 original_label="stockTrend +5y")
    source = yahoo(brief.ticker, "analysis/").model_copy(update={
        "reference": "Yahoo earnings trend · +5y annualized estimate, revision date unavailable"})
    result.record(dict(ticker=brief.ticker, estimated_eps_growth_5y=value, unit="fraction"),
                  source, "Five-year annual EPS growth estimate at retrieval", observations=[point])


def _bank_peers(result: Result, brief, matches) -> None:
    """Annual earnings and two balance sheets, never an undated TTM ratio."""
    for code, peer in matches[:3]:
        if code == brief.ticker or _industry(peer.get("industry")).casefold() != _industry(brief.industry).casefold():
            continue
        asset = yf.Ticker(code)
        income = fetch(result, "Yahoo peer earnings", lambda: asset.get_income_stmt(freq="yearly", pretty=False))
        if income is None or "NetIncomeCommonStockholders" not in income.index:
            continue
        equity = fetch(result, "Yahoo peer equity", lambda: asset.get_balance_sheet(freq="yearly", pretty=False))
        if equity is None or "CommonStockEquity" not in equity.index:
            continue
        dates = sorted(set(equity.columns), reverse=True)
        if len(dates)<2 or dates[0] not in income.columns:
            continue
        end, previous = dates[:2]
        if not 350 <= (end-previous).days <= 380 or not 0 <= (brief.as_of-end.date()).days <= 475:
            continue
        if not income.index.is_unique or not equity.index.is_unique or not income.columns.is_unique or not equity.columns.is_unique:
            continue
        values = [number(income.loc["NetIncomeCommonStockholders",end]), number(equity.loc["CommonStockEquity",previous]),
                  number(equity.loc["CommonStockEquity",end])]
        if None in values or min(values[1:]) <= 0:
            continue
        profit, opening, closing = (Decimal(str(x)) for x in values)
        point = FinancialObservation(
            metric=f"Peer annualized ROE · {code}", unit="fraction", value=2*profit/(opening+closing),
            period=FinancialPeriod(end=end.date(), label="benchmark"),
            method="Annual common earnings / average common equity",
            operands={"profit":profit,"opening":opening,"closing":closing})
        src = yahoo(code,"financials/").model_copy(update={
            "listing":brief.ticker, "issuer_id":code,
            "reference":f"{code} · {brief.industry} matched to {brief.ticker} by industry, currency, session and size",
            "related_urls":{"Equity":yahoo(code,"balance-sheet/").url}})
        result.record({"ticker":brief.ticker,"peer":code,"end":point.period.end,"annual_roe":str(point.value)},
                      src,src.reference,point.period,observations=[point])


def reviewed_filings(brief, records: list[Evidence]) -> Result:
    """Local supplement only after the provider pass. Never infer a group from sector alone."""
    try:
        return _reviewed_filings(brief, records)
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError):
        failed = Result()
        failed.missing("Valuation filing", "Could not validate the dated filing supplement")
        return failed


def _reviewed_filings(brief, records: list[Evidence]) -> Result:
    """Dated, manually reviewed filing extracts. No price, forecast or model choice in the catalog."""
    result = Result()
    path = Path(__file__).with_name("valuation_filings.json")
    row = json.loads(path.read_text(encoding="utf8")).get(brief.ticker)
    if not row or row["currency"] != brief.currency or row.get("listing") != brief.ticker:
        return result
    start, end, release = (date.fromisoformat(row[key]) for key in ("start", "end", "published"))
    if not start <= end <= release < brief.as_of:
        return result
    if (brief.as_of-end).days > 155:
        result.missing("Valuation filing", f"Stale filing for {brief.ticker} ended {end}. Excluded after 155 days.")
        return result
    bank = "roe" in row
    sector = profile(brief)
    if bank and (not sector or sector.name != "Banking"):
        return result
    available = [e for e in records if e.source.listing == brief.ticker and e.available_by(brief.as_of)]
    supplied = set()
    provider_peers = set()
    for e in available:
        obs = {o.metric:o for o in e.observations if o.period and end <= o.period.end <= brief.as_of}
        if not obs:
            continue
        if e.source.reporting_basis == row["basis"]:
            code = e.source.issuer_id
            peer = obs.get(f"Peer annualized ROE · {code}")
            if (code and code != brief.ticker and peer and peer.unit == "fraction"
                    and peer.period.start == start and peer.period.end == end and e.source.url):
                provider_peers.add(code)
        if bank:
            reported = obs.get("Annualized YTD ROE")
            if (reported and not reported.method and reported.unit == "fraction" and e.source.reporting_basis
                    and (reported.period.end > end or e.source.reporting_basis != row["basis"])):
                return result
            if e.source.reporting_basis != row["basis"]:
                continue
            for key, point in obs.items():
                if (point.period.label != "interim" or point.period.end != end or point.period.start != start
                        or point.method):
                    continue
                unit = {"Annualized YTD ROE": "fraction", "Interim book value per share": brief.currency+"/share",
                        "Ordinary shares": "shares"}.get(key, brief.currency)
                if point.unit == unit:
                    supplied.add(key)
            if {"Ordinary shares", "Common equity"} <= supplied:
                supplied.add("Interim book value per share")
        elif ({"Operating cash flow","Capital expenditure","Diluted average shares","Net borrowing"} <= obs.keys()
              or {"Interim operating cash flow","Interim capex","Interim net borrowing","Interim diluted shares"} <= obs.keys()):
            return result
    period = FinancialPeriod(start=start, end=end, label="interim")
    common = dict(listing=brief.ticker, retrieved_at=now(), reporting_basis=row["basis"])
    sources = {"Annual statements": row["annual"]} if "annual" in row else {
        "First quarter": row["june"], "Half year": row["september"],
    }
    source = Source(**common, name=row["name"], url=row["url"], reference=row["reference"],
                    published_on=release, related_urls=sources)
    observations = []

    def add(metric, value, unit, window=period):
        if metric not in supplied:
            observations.append(FinancialObservation(metric=metric, value=value, unit=unit, period=window))

    if "roe" in row:
        if Decimal(row["q1"]) + Decimal(row["q2"]) != Decimal(row["half"]):
            raise ValueError("Quarterly profits do not reconcile with half-year profit")
        add("Annualized YTD ROE", row["roe"], "fraction")
        add("Interim book value per share", row["book"], brief.currency+"/share")
        split = date.fromisoformat(row["q1_end"])
        if not 75 <= (split-start).days <= 105 or not 75 <= (end-split).days <= 105:
            raise ValueError("Invalid half-year intervals")
        for key, label, first, last in (("q1", "First quarter PAT", start, split),
                                        ("q2", "Second quarter PAT", split+timedelta(days=1), end)):
            window = FinancialPeriod(start=first, end=last, label="quarterly")
            if not any(o.metric == label and o.period == window and o.unit == brief.currency
                       for e in available if e.source.reporting_basis == row["basis"] for o in e.observations):
                add(label, Decimal(row[key])*100000, brief.currency, window)
        for key, label in [("half","YTD profit"), ("dividends_paid","YTD dividends paid")]:
            add(label, Decimal(row[key])*100000, brief.currency)
    else:
        for key, label in [("operating","Interim operating cash flow"), ("capex","Interim capex"),
                           ("net_borrowing","Interim net borrowing"), ("diluted","Interim diluted shares")]:
            add(label, Decimal(row[key])*1000000, "shares" if key=="diluted" else brief.currency)
    if observations:
        source.reference = "Dated filing fallback · " + source.reference
        result.record({"ticker":brief.ticker, "end":end, "issuer":row["name"],
                       "interim":{o.metric:str(o.value) for o in observations}}, source, row["reference"],
                      period, observations=observations)
    if len(provider_peers) >= 3:
        return result
    for code, opening, closing, c0, r0, c1, r1, profit in row.get("peers", []):
        if code in provider_peers or code == brief.ticker or not code.endswith(".NS") or not bank:
            continue
        published = datetime.strptime(closing.split("_")[1][:8], "%d%m%Y").date()
        if published >= brief.as_of:
            continue
        root = "https://nsearchives.nseindia.com/corporate/ixbrl/INTEGRATED_FILING_BANKING_"
        peer = Source(**common, name="NSE India", issuer_id=code, published_on=published, url=root+closing+"_iXBRL_WEB.html",
                      reference=f"{code} private sector bank, standalone capital, reserves and H1 PAT in INR lakh",
                      related_urls={"Opening equity":root+opening+"_iXBRL_WEB.html"})
        operands = dict(zip(("opening capital","opening reserves","closing capital","closing reserves","H1 PAT"),
                             map(Decimal,(c0,r0,c1,r1,profit)), strict=True))
        equity_sum = sum(operands.values())-operands["H1 PAT"]
        if equity_sum <= 0:
            continue
        point = FinancialObservation(metric=f"Peer annualized ROE · {code}", unit="fraction", period=period,
                                      method="Twice standalone H1 PAT / mean opening and closing equity",
                                      operands=operands, value=4*operands["H1 PAT"]/equity_sum)
        result.record({"ticker":brief.ticker, "peer":code, "end":end, "annualized_roe":str(point.value)},
                      peer, peer.reference, period, observations=[point])
    return result


def bind_benchmarks(brief, config):
    def valuation_benchmarks(ticker: str) -> Result:
        """Retrieve recent, comparable industry and historical valuation medians for the verified listing."""
        if ticker != brief.ticker:
            raise ValueError("Unexpected issuer")
        result = Result()
        if brief.as_of != date.today():
            result.missing("Benchmarks", "Current providers cannot reconstruct historical information sets")
            return result
        if brief.industry and brief.currency in {"INR", "USD"}:
            _peers(result, fetch(result, "Yahoo peers", lambda: _screen(brief)), brief)
        if finnhub_symbol(ticker) and config.finnhub_api_key.get_secret_value():
            _history(result, fetch(result, "Finnhub valuations", lambda: finnhub("stock/metric", ticker, metric="all")), brief)
        _growth(result, brief)
        if not any(row.get("multiples") for row in result.data):
            result.missing("Benchmarks", "No comparable industry cohort or complete five-year series")
        return result
    return as_tool(valuation_benchmarks)
