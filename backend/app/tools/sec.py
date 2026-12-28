"""Optional SEC filings for verified US listings. Only fixed EDGAR resources are fetched."""

from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from html.parser import HTMLParser
import json
import re
from threading import Lock
import time

import httpx

from app.core.config import get_settings
from app.core.execution import execution_context
from app.tools.news_events import attach_event
from app.models.evidence import FinancialObservation, FinancialPeriod, Source
from app.models.schemas import ResearchError
from app.tools.market_data import Result, now


class _Unavailable(Exception):
    """A fixed diagnostic, never the exception, user agent or external body."""


_EXCHANGES = {
    "NMS": "NASDAQ", "NGM": "NASDAQ", "NCM": "NASDAQ", "NASDAQ": "NASDAQ",
    "NASDAQGS": "NASDAQ", "NASDAQGM": "NASDAQ", "NASDAQCM": "NASDAQ",
    "NYQ": "NYSE", "NYSE": "NYSE",
}
_transport: httpx.BaseTransport | None = None
_lock = Lock()
_next_request = 0.0
# Only public immutable raw responses, never job data. Reapply the cutoff on each read.
_cache: OrderedDict[str, tuple[float, bytes, datetime, str]] = OrderedDict()


def _clear_cache():
    global _next_request
    with _lock:
        _cache.clear()
        _next_request = 0.0


def _remaining(deadline: float) -> float:
    execution = execution_context.get()
    seconds = deadline - time.monotonic()
    if execution:
        if execution.cancelled.is_set():
            raise _Unavailable("cancelled")
        seconds = min(seconds, execution.remaining_seconds())
    if seconds <= 0:
        raise _Unavailable("timeout")
    return seconds


def _read(url: str, agent: str, deadline: float, *, document=False) -> tuple[bytes, datetime]:
    """Serialize in-flight requests, including different roles sharing the issuer's public records."""
    global _next_request
    if not re.fullmatch(
        r"https://(?:www\.sec\.gov/files/company_tickers_exchange\.json|"
        r"data\.sec\.gov/(?:submissions|api/xbrl/companyfacts)/CIK[0-9]{10}\.json|"
        r"www\.sec\.gov/Archives/edgar/data/[0-9]{1,10}/[0-9]{18}/[A-Za-z0-9][A-Za-z0-9_.-]{0,150}\.html?)",
        url, re.ASCII,
    ):
        raise _Unavailable("unsafe_resource")
    if not _lock.acquire(timeout=_remaining(deadline)):
        raise _Unavailable("timeout")
    try:
        cached = _cache.get(url)
        if cached and cached[0] > time.monotonic():
            if cached[3]:
                raise _Unavailable(cached[3])
            return cached[1], cached[2]
        delay = _next_request - time.monotonic()
        if delay >= _remaining(deadline):
            raise _Unavailable("rate_limit")
        if delay > 0:
            time.sleep(delay)
        execution = execution_context.get()
        if execution and not execution.allow_data_request("SEC EDGAR"):
            raise _Unavailable("data_budget_exhausted")
        # At most five starts per second per process. No SDK or application retries.
        _next_request = time.monotonic() + 0.2
        limit = 2_000_000 if document else 16_000_000
        body = bytearray()
        error = ""
        try:
            with httpx.Client(transport=_transport, follow_redirects=False, trust_env=False,
                              timeout=_remaining(deadline), headers={"User-Agent": agent, "Accept-Encoding": "identity"}) as client:
                with client.stream("GET", url) as response:
                    if response.status_code == 429:
                        retry = response.headers.get("Retry-After", "")
                        _next_request = time.monotonic() + (int(retry) if re.fullmatch(r"[0-9]{1,5}", retry) else 60)
                        raise _Unavailable("rate_limit")
                    if response.status_code != 200:
                        raise _Unavailable(f"http_{response.status_code}")
                    if response.headers.get("content-encoding", "identity").lower() != "identity":
                        raise _Unavailable("unsupported_encoding")
                    mime = response.headers.get("content-type", "").split(";")[0].strip().lower()
                    if mime not in ({"text/html", "application/xhtml+xml"} if document else {"application/json"}):
                        raise _Unavailable("unsupported_content")
                    for chunk in response.iter_bytes(65536):
                        _remaining(deadline)
                        if len(body) + len(chunk) > limit:
                            raise _Unavailable("size_limit")
                        body.extend(chunk)
        except httpx.TimeoutException:
            error = "timeout"
        except httpx.HTTPError:
            error = "transport"
        except _Unavailable as exc:
            error = str(exc)
        retrieved = now()
        data = b"" if error else bytes(body)
        _cache[url] = (time.monotonic() + (10 if error else 120), data, retrieved, error)
        while len(_cache) > 16 or sum(len(entry[1]) for entry in _cache.values()) > 48_000_000:
            _cache.popitem(last=False)
        if error:
            raise _Unavailable(error)
        return data, retrieved
    finally:
        _lock.release()


def _json(url, agent, deadline):
    raw, retrieved = _read(url, agent, deadline)
    data = json.loads(raw, parse_float=Decimal)
    _remaining(deadline)
    return data, retrieved


@dataclass(frozen=True)
class _Filing:
    accession: str
    form: str
    filed: date
    accepted: datetime | None
    period: date
    url: str


def _issuer(ticker: str, exchange: str, cutoff: date, agent: str, deadline: float):
    venue = _EXCHANGES.get((exchange or "").upper())
    if not venue or not re.fullmatch(r"[A-Z][A-Z0-9-]{0,12}", ticker):
        raise _Unavailable("unsupported_listing")
    if not agent or not agent.isascii() or not agent.isprintable() or not re.fullmatch(
        r"[ -~]{2,130} [^@\s]+@[^@\s]+\.[^@\s]+", agent
    ):
        raise _Unavailable("contact_required")
    directory, _ = _json("https://www.sec.gov/files/company_tickers_exchange.json", agent, deadline)
    fields = directory["fields"]
    matches = {str(row[fields.index("cik")]) for row in directory["data"]
               if row[fields.index("ticker")] == ticker
               and str(row[fields.index("exchange")]).upper() == venue}
    if len(matches) != 1 or not re.fullmatch(r"[0-9]{1,10}", next(iter(matches))):
        raise _Unavailable("issuer_mismatch")
    cik = matches.pop().zfill(10)
    details, _ = _json(f"https://data.sec.gov/submissions/CIK{cik}.json", agent, deadline)
    pairs = zip(details["tickers"], details["exchanges"], strict=True)
    if str(details["cik"]).zfill(10) != cik or (ticker, venue) not in {(t, e.upper()) for t, e in pairs}:
        raise _Unavailable("issuer_mismatch")
    recent = details["filings"]["recent"]
    filings = {}
    for i, form in enumerate(recent["form"][:1000]):
        if form not in {"10-Q", "10-K", "10-Q/A", "10-K/A", "8-K"}:
            continue
        try:
            acc = recent["accessionNumber"][i]
            doc = recent["primaryDocument"][i]
            filed = date.fromisoformat(recent["filingDate"][i])
            period = date.fromisoformat(recent["reportDate"][i])
            stamp = recent["acceptanceDateTime"][i] if "acceptanceDateTime" in recent else None
            accepted = datetime.fromisoformat(stamp) if stamp else None
            if accepted and accepted.tzinfo:
                accepted = accepted.astimezone(timezone.utc)
            else:
                accepted = None
            if (not re.fullmatch(r"[0-9]{10}-[0-9]{2}-[0-9]{6}", acc)
                    or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,150}\.html?", doc, re.ASCII)
                    or period > filed or filed > cutoff or (accepted and accepted.date() > cutoff)
                    or (filed == cutoff and (not accepted or accepted.date() != filed))):
                continue
            url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}/{doc}"
            filings[acc] = _Filing(acc, form, filed, accepted, period, url)
        except (KeyError, TypeError, ValueError, IndexError):
            continue
    return cik, filings, len(details["tickers"]) == 1


def _source(ticker, cik, filing, retrieved, **context):
    # Acceptance may precede dissemination on the next business day. In that
    # case keep only the reported filing day for the conservative cutoff.
    exact = filing.accepted if filing.accepted and filing.accepted.date() == filing.filed else None
    return Source(name="SEC EDGAR", reference=f"CIK {cik} · {filing.form} · {filing.accession} · filed {filing.filed}",
                  url=filing.url, retrieved_at=retrieved, published_at=exact,
                  published_on=None if exact else filing.filed, listing=ticker, issuer_id=cik,
                  accession=filing.accession, form=filing.form, **context)


# Canonical report metric, Yahoo-compatible statement field and accepted issuer-wide US-GAAP concepts.
_CONCEPTS = (
    ("Revenue", "income", "Total Revenue", ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet")),
    ("Net income", "income", "Net Income", ("NetIncomeLoss",)),
    ("Operating income", "income", "Operating Income", ("OperatingIncomeLoss",)),
    ("Gross profit", "income", "Gross Profit", ("GrossProfit",)),
    ("Diluted EPS", "income", "Diluted EPS", ("EarningsPerShareDiluted",)),
    ("Diluted average shares", "income", "Diluted Average Shares",
     ("WeightedAverageNumberOfDilutedSharesOutstanding",)),
    ("Basic average shares", "income", "Basic Average Shares",
     ("WeightedAverageNumberOfSharesOutstandingBasic",)),
    ("Ordinary shares", "balance", "Ordinary Shares Number", ("CommonStockSharesOutstanding",)),
    ("Common earnings", "income", "Net Income Common Stockholders",
     ("NetIncomeLossAvailableToCommonStockholdersBasic",)),
    ("Operating cash flow", "cash_flow", "Operating Cash Flow", ("NetCashProvidedByUsedInOperatingActivities",)),
    ("Capital expenditure", "cash_flow", "Capital Expenditure", ("PaymentsToAcquirePropertyPlantAndEquipment",)),
    ("Current assets", "balance", "Current Assets", ("AssetsCurrent",)),
    ("Current liabilities", "balance", "Current Liabilities", ("LiabilitiesCurrent",)),
    ("Total assets", "balance", "Total Assets", ("Assets",)),
    ("Total liabilities", "balance", "Total Liabilities Net Minority Interest", ("Liabilities",)),
    ("Stockholders equity", "balance", "Stockholders Equity", ("StockholdersEquity",)),
    ("Cash and equivalents", "balance", "Cash And Cash Equivalents", ("CashAndCashEquivalentsAtCarryingValue",)),
)


_OCF = "Operating cash flow"


def _eligible(fact, filings, annual, instant, *, allow_ytd=False):
    filing = filings.get(fact["accn"])
    if (not filing or filing.form != fact["form"] or fact["filed"] != filing.filed.isoformat()
            or filing.form.removesuffix("/A") != ("10-K" if annual else "10-Q")
            or fact["end"] != filing.period.isoformat()
            or fact["fp"] not in ({"FY"} if annual else {"Q1", "Q2", "Q3"})
            or not re.fullmatch(r"[0-9]{4}", str(fact["fy"]))
            or any(fact.get(k) for k in ("segment", "dimensions", "scenario"))):
        return None
    start = date.fromisoformat(fact["start"]) if fact.get("start") else None
    if instant != (start is None):
        return None
    if start:
        days = (filing.period - start).days + 1
        if not (350 <= days <= 380 if annual else 77 <= days <= 105):
            ytd_days = {"Q2": (168, 196), "Q3": (252, 294)}.get(fact["fp"])
            if not allow_ytd or not ytd_days or not ytd_days[0] <= days <= ytd_days[1]:
                return None
    value = fact["val"]
    if type(value) not in (int, Decimal) or not Decimal(value).is_finite() or abs(value) > 10**20:
        return None
    return filing, start, str(fact["fy"]), fact["fp"], value


def _quarter_flow(key, cumulative, filings):
    """Subtract comparable YTD flows only when both original vintage contexts are unambiguous."""
    filing, fy, fp = key
    current = cumulative[key]
    if len(current) != 1:
        return "Conflicting cumulative cash flow contexts in the SEC filing"
    start, value = next(iter(current))
    prior_fp = {"Q2": "Q1", "Q3": "Q2"}[fp]
    prior_keys = [k for k in cumulative if k[1:] == (fy, prior_fp)]
    if len(prior_keys) != 1 or len(cumulative[prior_keys[0]]) != 1:
        return "A unique prior cumulative operating cash flow is missing for the same fiscal year"
    prior = prior_keys[0][0]
    prior_start, prior_value = next(iter(cumulative[prior_keys[0]]))
    if (prior_start != start or prior.filed >= filing.filed
            or not 77 <= (filing.period - prior.period).days <= 105):
        return "Cumulative cash flows have incompatible dates or filing order"
    if any(f.form == "10-Q/A" and f.period in {prior.period, filing.period} for f in filings.values()):
        return "Amendment present. Cumulative cash flows require a reconciled reporting basis"
    return prior, start, value, prior_value


def _statements(result, ticker, cik, filings, single_class, frequency, agent, deadline):
    data, retrieved = _json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json", agent, deadline)
    if str(data["cik"]).zfill(10) != cik:
        raise _Unavailable("issuer_mismatch")
    taxonomy = data["facts"]["us-gaap"]
    groups = defaultdict(dict)
    cumulative = defaultdict(set)
    for metric, section, label, tags in _CONCEPTS:
        _remaining(deadline)
        eps = metric == "Diluted EPS"
        share_count = metric in {"Basic average shares", "Diluted average shares", "Ordinary shares"}
        if (eps or share_count or metric == "Common earnings") and not single_class:
            continue
        unit = "shares" if share_count else "USD/shares" if eps else "USD"
        for tag in tags:
            rows = taxonomy.get(tag, {}).get("units", {}).get(unit, [])
            for fact in rows:
                try:
                    match = _eligible(fact, filings, frequency == "annual", section == "balance",
                                      allow_ytd=metric == _OCF and frequency == "quarterly")
                except (KeyError, TypeError, ValueError):
                    continue
                if not match:
                    continue
                filing, start, fy, fp, value = match
                if share_count and value <= 0:
                    continue
                fields = groups[(filing, fy, fp)]
                if metric == _OCF and frequency == "quarterly":
                    ytd = (filing.period - start).days + 1 > 105
                    if fp == "Q1" or ytd:
                        cumulative[(filing, fy, fp)].add((start, value))
                    if ytd:
                        continue
                prior = fields.get(metric)
                if prior is not None and prior[:2] != (start, value):
                    fields[metric] = ()  # Ambiguous contexts within a filing.
                elif prior is None:
                    fields[metric] = (start, value, section, label, tag, unit)
    for (filing, fy, fp), fields in sorted(groups.items(), key=lambda g: (g[0][0].period, g[0][0].filed), reverse=True)[:10]:
        observations = []
        statements = defaultdict(dict)
        metrics = {}
        related = {}
        assumptions = []
        for metric, definition in fields.items():
            if not definition:
                result.missing(metric, "Conflicting SEC contexts in the same filing")
                continue
            start, value, section, label, tag, unit = definition
            period = FinancialPeriod(start=start, end=filing.period, label=frequency)
            observations.append(FinancialObservation(
                metric=metric, value=value, unit="USD/share" if unit == "USD/shares" else unit,
                period=period, original_label=tag, original_value=str(value), original_unit=unit,
            ))
            statements[section][label] = value
            metrics[metric.lower().replace(" ", "_")] = value
        key = (filing, fy, fp)
        if fp in {"Q2", "Q3"} and key in cumulative and fields.get(_OCF) != ():
            flow = _quarter_flow(key, cumulative, filings)
            if isinstance(flow, str):
                if _OCF not in fields:
                    result.missing(f"{filing.period} quarterly operating cash flow", flow)
            else:
                prior, start, value, prior_value = flow
                quarter_start = prior.period + timedelta(days=1)
                if any(obs.period.start not in (None, quarter_start) for obs in observations):
                    result.missing(_OCF, "Cumulative dates do not match the current quarter's income statement")
                else:
                    quarter = Decimal(value) - Decimal(prior_value)
                    tag = "NetCashProvidedByUsedInOperatingActivities"
                    operands = {}
                    for entry, amount in ((filing, value), (prior, prior_value)):
                        role = f"YTD {start} to {entry.period} (USD)"
                        operands[role] = Decimal(amount)
                        assumptions.append(f"{role} · {tag} · {amount} · {entry.accession} filed {entry.filed}")
                    related[f"Prior YTD to {prior.period} · {prior.accession}"] = prior.url
                    if _OCF in fields:
                        if fields[_OCF][1] != quarter:
                            result.missing(f"{filing.period} operating cash flow reconciliation",
                                           "Direct quarterly cash flow conflicts with cumulative disclosures. "
                                           "Retained the reported amount and both cumulative inputs.")
                    else:
                        observations.append(FinancialObservation(
                            metric=_OCF, value=quarter, unit="USD", original_label=tag, original_unit="USD",
                            period=FinancialPeriod(start=quarter_start, end=filing.period, label="quarterly"),
                            method="Current fiscal YTD operating cash flow minus prior fiscal YTD operating cash flow",
                            operands=operands,
                        ))
                        statements["cash_flow"]["Operating Cash Flow"] = quarter
                        metrics["operating_cash_flow"] = quarter
        if not observations:
            continue
        source = _source(ticker, cik, filing, retrieved, reporting_basis="consolidated", related_urls=related,
                         fiscal_year=fy, fiscal_quarter=fp if fp != "FY" else None)
        result.record({"ticker": ticker, "frequency": frequency, "end": filing.period, "currency": "USD",
                       "statements": dict(statements), "metrics": metrics,
                       "units": {"monetary": "USD", "EPS": "USD/share"}},
                      source, f"{ticker} {frequency} financial statements",
                      FinancialPeriod(end=filing.period, label=frequency), observations=observations,
                      assumptions=assumptions)


class _VisibleText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.hidden = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        style = re.sub(r"\s+", "", attributes.get("style") or "").lower()
        if (tag in {"script", "style", "ix:header", "ix:hidden", "head", "template", "noscript"}
                or "hidden" in attributes or attributes.get("aria-hidden") == "true"
                or "display:none" in style or "visibility:hidden" in style
                or (self.hidden and tag == self.hidden[-1])):
            self.hidden.append(tag)

    def handle_endtag(self, tag):
        if self.hidden and tag == self.hidden[-1]:
            self.hidden.pop()

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def _development(result, ticker, cik, filings, start, agent, deadline):
    # Read one primary filing. Only allowlisted section headings can leave this adapter.
    latest = max((f for f in filings.values() if f.form == "8-K" and f.accepted and f.filed >= start
                  and f.accepted.date() == f.filed), key=lambda f: f.accepted, default=None)
    if not latest:
        return
    body, retrieved = _read(latest.url, agent, deadline, document=True)
    parser = _VisibleText()
    parser.feed(body.decode("utf-8", errors="replace"))
    parser.close()
    text = " ".join(" ".join(parser.parts).split())
    _remaining(deadline)
    heading = re.search(r"\bItem\s+(?:2\.02[. :\-]{1,5}Results of Operations and Financial Condition|"
                        r"1\.01[. :\-]{1,5}Entry into a Material Definitive Agreement|"
                        r"2\.01[. :\-]{1,5}Completion of Acquisition or Disposition of Assets)\b",
                        text, re.I | re.ASCII)
    if heading:
        source = _source(ticker, cik, latest, retrieved)
        headline = f"{ticker} filed Form 8-K — {heading.group()}"
        result.record({"ticker": ticker, "headline": headline, "publisher": source.name,
                       "url": str(source.url), "published_at": latest.accepted,
                       "retrieved_at": retrieved, "provider": source.name}, source, headline)
        attach_event(result, official=True)


def _lookup(ticker, exchange, cutoff, agent, *, frequency=None, start=None):
    result = Result()
    deadline = time.monotonic() + get_settings().data_timeout_seconds
    try:
        cik, filings, single = _issuer(ticker, exchange, cutoff, agent, deadline)
        if start is not None:
            _development(result, ticker, cik, filings, start, agent, deadline)
        elif frequency in {"quarterly", "annual"}:
            _statements(result, ticker, cik, filings, single, frequency, agent, deadline)
        if not result.data:
            result.missing("SEC EDGAR", "No eligible issuer filing for this period and basis")
        return result
    except _Unavailable as exc:
        code = str(exc)
    except (KeyError, ValueError, TypeError, AttributeError, IndexError, RecursionError, ArithmeticError):
        code = "invalid_response"
    result.errors.append(ResearchError(stage="SEC EDGAR", code=code, message="SEC source unavailable",
                                       occurred_at=now(), retryable=code in {"timeout", "rate_limit", "transport"}))
    return result


def sec_financials(ticker: str, frequency: str, cutoff: date, *, exchange: str, user_agent: str) -> Result:
    """Recent issuer-wide Company Facts matched to the same accession in Submissions."""
    return _lookup(ticker, exchange, cutoff, user_agent, frequency=frequency)


def sec_developments(ticker: str, start: date, end: date, *, exchange: str, user_agent: str) -> Result:
    """Retrieve a dated issuer development from a primary Form 8-K."""
    return _lookup(ticker, exchange, end, user_agent, start=start)
