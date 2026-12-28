"""Issuer-controlled evidence. Use only listing-bound provider profiles and operator overrides."""
from datetime import date, datetime, timedelta
from decimal import Decimal
from io import BytesIO
from ipaddress import ip_address
import re
import socket
from typing import Literal
from urllib.parse import urljoin, urlsplit

import httpx
from bs4 import BeautifulSoup

from app.agents.guardrails import detect_prompt_injection, make_error
from app.agents.observed_findings import mentions_company
from app.core.config import Settings
from app.core.execution import execution_context
from app.models.evidence import FinancialObservation, FinancialPeriod, Source
from app.models.schemas import ResearchBrief
from app.tools.contracts import as_tool
from app.tools.market_data import Result, now
from app.workflow.sectors import profile
from app.tools.news_events import attach_event
from app.tools.tavily_search import _publisher, discover

Focus = Literal["results", "segments", "risks", "events"]
PATTERNS = {
    "results": r"revenue|earnings|profit|cash flow|margin|results",
    "segments": r"segment|businesses|cigarette|FMCG|paperboard|agri|data center",
    "risks": r"competition|regulat|risk|exposure|supply|tax|uncertain",
    "events": r"demerger|restructur|dividend|buyback|launch|announc|acquisition",
}
METRICS = {key.casefold(): key for key in (
    "Revenue", "Net income", "Gross profit", "Operating income", "Operating cash flow", "Total assets",
    "Total debt", "Free cash flow", "Capital expenditure",
)}
METRICS.update({"revenue from operations": "Revenue", "profit after tax": "Net income"})
METRICS.update({"net interest income": "Net interest income", "nii": "Net interest income",
                "advances": "Advances", "deposits": "Deposits", "total deposits": "Deposits"})
RATIOS = {
    "net interest margin": "Net interest margin", "nim": "Net interest margin",
    "gross npa": "Gross NPA ratio", "gnpa": "Gross NPA ratio", "gross npa ratio": "Gross NPA ratio",
    "net npa": "Net NPA ratio", "nnpa": "Net NPA ratio", "net npa ratio": "Net NPA ratio",
    "cet1": "CET1 ratio", "cet1 ratio": "CET1 ratio", "casa": "CASA ratio", "casa ratio": "CASA ratio",
    "credit cost": "Credit cost", "capital adequacy ratio": "Capital adequacy ratio",
}
METRICS.update({name.casefold(): name for name in (
    "AUM", "Disbursements", "Deal wins", "ARR", "Recurring revenue", "Customer acquisition cost",
    "Inventory", "Input costs", "Research and development", "Order book", "APE", "VNB",
    "Bookings", "Collections", "Spectrum liabilities",
)})
RATIOS.update({name.casefold(): name for name in (
    "Borrowing cost", "Attrition", "Utilisation", "Constant currency growth", "Net revenue retention",
    "Volume growth", "Market share", "Capacity utilisation", "Persistency", "Solvency ratio",
    "Same-store sales", "Regulated returns", "Churn",
)})
RATIOS.update({"utilization": "Utilisation", "capacity utilization": "Capacity utilisation",
               "constant-currency growth": "Constant currency growth", "nrr": "Net revenue retention"})
DATE_FORMATS = ("%Y-%m-%d", "%B %d, %Y", "%b %d, %Y", "%d %B %Y", "%d %b %Y", "%d %B, %Y",
                "%d-%b-%Y", "%d.%m.%Y")


def _date(value: str) -> date | None:
    value = re.sub(r"(?<=\d)(?:st|nd|rd|th)\b", "", " ".join(value.split()), flags=re.I)
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            continue
    return None


def _seeds(brief: ResearchBrief, config: Settings) -> list[str]:
    sites = config.investor_relations_urls.get(brief.ticker) or brief.issuer_sites
    seeds = []
    for site in sites:
        url = re.sub(r"^http://", "https://", site.strip(), flags=re.I)
        try:
            _publisher(url)
        except ValueError:
            continue
        seeds.append(url)
    return list(dict.fromkeys(seeds))[:3]


def _public_url(url: str) -> tuple[httpx.URL, str]:
    # Pin the validated address for this hop. Preserve the original Host and TLS identity.
    target = httpx.URL(url)
    host = target.host
    addresses = [ip_address(row[4][0]) for row in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)]
    if not addresses or any(not ip.is_global or ip.is_multicast or ip.is_reserved for ip in addresses):
        raise ValueError("Issuer host has a non-public address")
    address = min(addresses, key=lambda ip: ip.version)
    return target.copy_with(host=str(address)), host


def _authorized(url: str, hosts: set[str]) -> bool:
    try:
        _publisher(url)
        host = urlsplit(url).hostname
        return any(host == root or host.endswith("." + root) for root in hosts)
    except ValueError:
        return False


def _download(url: str, hosts: set[str], config: Settings) -> tuple[str, bytes]:
    execution = execution_context.get()
    for _ in range(3):
        if not _authorized(url, hosts) or not execution or not execution.allow_data_request("Investor relations"):
            raise ValueError("Invalid domain or exhausted request allowance")
        target, host = _public_url(url)
        with httpx.Client(trust_env=False) as client, client.stream(
            "GET", target, follow_redirects=False, headers={"Host": host},
            extensions={"sni_hostname": host}, timeout=min(config.data_timeout_seconds, execution.remaining_seconds()),
        ) as r:
            if r.is_redirect:
                url = urljoin(url, r.headers["location"])
                if "/captcha" in urlsplit(url).path.lower():
                    raise ValueError("Issuer document requires interactive access")
                continue
            r.raise_for_status()
            mime = r.headers.get("content-type", "").split(";")[0].lower()
            if mime not in {"application/pdf", "text/html", "application/xhtml+xml"}:
                raise ValueError("Unsupported document")
            content = bytearray()
            for chunk in r.iter_bytes(chunk_size=65536):
                if len(content) + len(chunk) > 12_000_000 or execution.remaining_seconds() <= 0:
                    raise ValueError("Document limit")
                content.extend(chunk)
            return url, bytes(content)
    raise ValueError("Redirect limit")


def _sector_unit(label, currency):
    """A row-specific physical unit must never inherit the table's monetary scale."""
    match = re.fullmatch(r"([a-z -]+?)\s*(?:\(([^()]+)\)|\[([^\[\]]+)\])", label)
    if not match:
        return None
    name = match[1].strip()
    unit = (match[2] or match[3]).strip()
    allowed = {
        "deliveries": {"vehicles": "vehicles", "units": "units"},
        "installed capacity": {"mw": "MW", "gw": "GW"},
        "production": {"boe/d": "boe/day", "bbl/d": "bbl/day", "mboe/d": "thousand boe/day"},
        "reserves": {"mmboe": "million boe", "boe": "boe"},
        "inventory turnover": {"x": "x", "times": "x"},
        "store expansion": {"stores": "stores"},
        "approvals": {"count": "approvals"},
    }
    if name == "subscribers" and unit in {"count", "millions", "million", "thousands"}:
        return "Subscribers", "subscribers", {"count": 1, "thousands": 1000}.get(unit, 10**6)
    if currency and name == "arpu" and unit in {currency.lower(), currency.lower() + "/month"}:
        return "ARPU", currency + ("/user/month" if "/" in unit else "/user"), 1
    if name == "refining margins" and unit == "usd/bbl":
        return "Refining margins", "USD/bbl", 1
    if unit in allowed.get(name, {}):
        return name.capitalize(), allowed[name][unit], 1
    return None


def _segment_metric(name, measure):
    """Accept explicitly labelled segments. Segment profit is not synonymous with EBITDA."""
    name = re.sub(r"^\s*(?:\([a-z]\)|[a-z]\))\s*", "", name, flags=re.I).strip()
    if not measure or not re.fullmatch(r"[A-Za-z][A-Za-z0-9 &/(),.'+-]{1,63}", name):
        return None
    if (detect_prompt_injection(name) or re.search(
            r"\b(?:total|less|net|inter[- ]?segment|eliminations?|consolidated|unallocated|"
            r"results?|expense|income|profit|assets|liabilities|tax|margin|adjusted|revenue|EBITDA)\b", name, re.I)):
        return None
    return f"Segment {measure} · {name}"


def _table(rows, published, default_currency):
    """Accept only explicitly dated and scaled columns. Keep adjustments and periods separate."""
    heading = " ".join(" ".join(row) for row in rows[:7]).lower()
    if re.search(r"non[- ]?gaap|adjusted|pro forma", heading):
        return
    basis = "consolidated" if "consolidated" in heading else "standalone" if "standalone" in heading else None
    if not basis or ("standalone" in heading and "consolidated" in heading):
        return
    units = re.findall(r"\b(millions?|billions?|crores?|lakhs?|thousands?)\b", heading)
    scales = {"million": 10**6, "billion": 10**9, "crore": 10**7, "lakh": 10**5, "thousand": 1000}
    scale = scales[units[0].rstrip("s")] if len(set(u.rstrip("s") for u in units)) == 1 else None
    rupees = re.search(r"₹|\binr\b|\brs\b", heading)
    dollars = "$" in heading or "usd" in heading
    if rupees and dollars:
        return
    currency = "INR" if rupees else "USD" if dollars else default_currency
    if re.search(r"€|£|\b(?:eur|gbp|jpy|cad|aud|hkd|cny)\b", heading):
        return
    if (currency and currency not in {"INR", "USD"}) or (default_currency and currency != default_currency):
        return
    labels = []
    dates = []
    for i, row in enumerate(rows[:12]):
        groups = re.findall(r"three months|\bquarter\b|twelve months|half year ended|year ended|six months|nine months", " ".join(row), re.I)
        if groups:
            mapping = {"quarter": "quarterly", "three months": "quarterly",
                       "twelve months": "annual", "year ended": "annual"}
            labels = [mapping.get(g.lower(), "interim") for g in groups]
        if not labels:
            continue
        dates = [_date(x) for x in row if x.casefold() not in {"particulars", "segment", "business segment"}]
        if not all(dates) and i and len(row) == len(rows[i-1]) and all(re.fullmatch(r"20\d\d", x) for x in row):
            dates = [_date(f"{month} {year}") for month, year in zip(rows[i-1], row)]
        if dates and all(dates) and (len(labels) == 1 or len(labels) == len(dates)
                                     or (labels in (["quarterly", "annual"], ["quarterly", "interim"]) and len(dates) == 4 and dates[:2] == dates[2:])):
            break
    else:
        return
    labels = [label for label in labels for _ in range(len(dates)//len(labels))]
    segment = None
    is_segment_table = bool(re.search(r"\bsegments?\b", heading))
    for row in rows[i+1:]:
        if len(row) == 1:
            header = re.fullmatch(r"(?:\d+[.)]?\s*)?segment\s+(revenue|ebitda)\s*:?", row[0], re.I)
            segment = ("EBITDA" if header[1].lower() == "ebitda" else "revenue") if header else None
            continue
        if len(row) != len(dates) + 1:
            continue
        key = re.sub(r"\s*\(?%\)?$", "", row[0].casefold()).strip()
        if segment and re.match(r"(?:total|less|net|segment|inter[- ]?segment)\b", key):
            segment = None
        segment_metric = _segment_metric(row[0], segment)
        if is_segment_table:
            inline = re.fullmatch(r"(.+?)\s*[-–:]\s*(revenue|EBITDA)", row[0], re.I)
            if inline:
                segment_metric = _segment_metric(inline[1], "revenue" if inline[2].lower() == "revenue" else "EBITDA")
        if segment_metric and (not scale or not (rupees or dollars)):
            continue
        ratio = key in RATIOS
        physical = _sector_unit(key, currency)
        if not physical and not ratio and ((not segment_metric and key not in METRICS) or not scale or not currency or "%" in row[0]):
            continue
        for val, end, label in zip(row[1:], dates, labels, strict=True):
            if ratio and "%" not in row[0] and not val.endswith("%"):
                continue
            raw = (val.removesuffix("%") if ratio else val).strip("$₹ ")
            loss = bool(segment_metric and "EBITDA" in segment_metric
                        and (raw.startswith(("-", "−")) or raw.startswith("(") and raw.endswith(")")))
            if loss:
                raw = raw[1:-1] if raw.startswith("(") else raw[1:]
            if label == "interim" or end > published or not re.fullmatch(r"(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?", raw):
                continue
            number = Decimal(raw.replace(",", "")) * (-1 if loss else 1)
            if physical:
                metric, unit, factor = physical
                if any(mark in val for mark in "$₹"):
                    continue
                yield basis, FinancialObservation(metric=metric, value=number * factor, unit=unit,
                    period=FinancialPeriod(end=end, label=label), original_label=row[0],
                    original_value=val, original_unit=row[0].split("(")[-1].split("[")[-1].rstrip(")]"))
                continue
            if ratio and number > 100 and RATIOS[key] not in {"Net revenue retention", "Solvency ratio"}:
                continue
            yield basis, FinancialObservation(
                metric=RATIOS[key] if ratio else segment_metric or METRICS[key],
                value=number / 100 if ratio else number * scale,
                unit="fraction" if ratio else currency, period=FinancialPeriod(end=end, label=label),
                original_label=row[0], original_value=val, original_unit="%" if ratio else f"{currency} {units[0]}",
            )


def _release_date(first):
    # A release dateline may include the issuing city. Do not infer publication from
    # quarter-end dates, filenames, the crawl clock or a board approval date.
    dates = re.findall(
        r"(?im)^[ \t]*(?:date(?:d)?\s*[:\-]?\s*|(?![^\n,]*\b(?:ended|period|approved|quarter|year)\b)[A-Z][A-Za-z .'-]{1,40},[ \t]*)?"
        r"(\d{1,2}(?:st|nd|rd|th)? [A-Za-z]+,? 20\d{2}|[A-Za-z]+ \d{1,2}, 20\d{2})[ \t]*:?[ \t]*$",
        first[:3500],
    )
    days = {_date(d) for d in dates}
    return days.pop() if len(days) == 1 else None


def _pages(data: bytes):
    if data.startswith(b"%PDF"):
        import pdfplumber
        with pdfplumber.open(BytesIO(data), pages=list(range(1, 13))) as pdf:
            if not pdf.pages:
                return
            first = pdf.pages[0].extract_text() or ""
            published = _release_date(first)
            if not published:
                return
            for page in pdf.pages:
                yield first, published, page.page_number, page.extract_text() or "", page.extract_tables()[:5]
                page.close()
    else:
        soup = BeautifulSoup(data, "html.parser")
        tag = soup.select_one('meta[property="article:published_time"],time[datetime],.article-date')
        if tag is None:
            lines = [p.get_text(" ", strip=True) for p in soup.select("p")[:8]]
            dates = {m[1] for line in lines if (m := re.match(
                r"^[A-Z][A-Z .,'-]{2,55}(?:, [A-Za-z.]+)?\s*[—–-]\s*([A-Za-z]+ \d{1,2}, 20\d{2})\s*[—–-]", line))}
            if len(dates) != 1:
                return
            stamp = dates.pop()
        else:
            stamp = tag.get("content") or tag.get("datetime") or tag.get_text(strip=True)
        published = _date(stamp.split("T")[0])
        if not published:
            return
        tables = []
        for table in soup.select("table")[:12]:
            rows = [[cell.get_text(" ", strip=True) for cell in row.select("th,td")]
                    for row in table.select("tr")[:120]]
            if table.caption:
                rows.insert(0, [table.caption.get_text(" ", strip=True)])
            tables.append(rows)
        text = "\n".join(p.get_text(" ", strip=True) for p in soup.select("p,li")[:400])
        yield soup.title.get_text(" ", strip=True) if soup.title else text[:300], published, 1, text, tables


_LONG_DATE = r"[A-Za-z]+ \d{1,2}, 20\d{2}"
_AMOUNT = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_PERCENT = r"(\d+(?:\.\d+)?)%"


def _bank_release(data: bytes, url: str, brief: ResearchBrief) -> Result:
    """Current, issuer-hosted releases only. An approval date is not a publication date."""
    import pdfplumber

    result = Result()
    today = now().date()
    if brief.as_of != today or brief.currency != "INR":
        return result
    with pdfplumber.open(BytesIO(data), pages=[1, 2, 3, 4]) as pdf:
        if not pdf.pages:
            return result
        first = " ".join((pdf.pages[0].extract_text() or "").split())
        if not re.search(r"\b(?:news|press) release\b", first[:120], re.I) or not mentions_company(
            first[:350], brief.company, brief.ticker
        ):
            return result
        approval = re.search(
            rf"board of directors .{{0,120}}approved .{{0,100}}quarter ended ({_LONG_DATE}),?"
            rf" at its meeting held .{{0,100}}?({_LONG_DATE})\.", first, re.I,
        )
        if not approval or not re.search("standalone financial results", first, re.I):
            return result
        end, approved = map(_date, approval.groups())
        if not end or not approved or not end < approved <= today or (today - end).days > 155:
            return result
        period = FinancialPeriod(end=end, label="quarterly")
        day = re.escape(approval[1])
        amount = rf"₹\s*({_AMOUNT}) billion"
        rules = [
            ("Net interest income", rf"net interest income(?: \([^)]+\))? for the quarter ended {day} "
             rf"(?:(?:grew|increased|decreased|fell) by [\d.]+% to|was|stood at) {amount}", "INR"),
            ("Gross advances", rf"gross advances were at {amount} as of {day}", "INR"),
            ("CASA ratio", rf"CASA deposits comprising {_PERCENT} of total deposits as of {day}", "fraction"),
            ("Gross NPA ratio", rf"gross non-performing assets were at {_PERCENT} of gross advances as on {day}", "fraction"),
            ("Net NPA ratio", rf"net non-performing assets were at {_PERCENT} of net advances as on {day}", "fraction"),
        ]
        for page in pdf.pages:
            text = " ".join((page.extract_text() or "").split())
            if page.page_number == 1:
                text = re.split("standalone financial results", text, maxsplit=1, flags=re.I)[1]
            parts = re.split(r"consolidated financial results", text, maxsplit=1, flags=re.I)
            if detect_prompt_injection(parts[0]):
                break
            points = []
            for metric, pattern, unit in rules:
                matches = list(re.finditer(pattern, parts[0], re.I))
                if len(matches) != 1:
                    continue
                match = matches[0]
                value = Decimal(match[1].replace(",", ""))
                if unit == "fraction" and value > 100:
                    continue
                points.append(FinancialObservation(
                    metric=metric, period=period, unit=unit, value=value / 100 if unit == "fraction" else value * 10**9,
                    original_label=metric, original_value=match[1], original_unit="%" if unit == "fraction" else "INR billion",
                ))
                # Only accept both explicit bases immediately following this quarter's income comparison.
                if metric == "Net interest income":
                    margins = re.match(
                        rf"[^.]*?(?:\.\d+[^.]*)?\.\s+Net interest margin was at {_PERCENT} on total assets, "
                        rf"and {_PERCENT} based on interest earning assets\.", parts[0][match.end():], re.I,
                    )
                    if margins and all(Decimal(n) <= 100 for n in margins.groups()):
                        for basis, raw in zip(("total assets", "interest earning assets"), margins.groups()):
                            points.append(FinancialObservation(
                                metric=f"Net interest margin ({basis})", period=period,
                                value=Decimal(raw) / 100, unit="fraction", original_label=f"NIM on {basis}",
                                original_value=raw, original_unit="%",
                            ))
            if points:
                ref = f"Page {page.page_number}, standalone quarter ended {end}, approved {approved}, publication date unverified"
                source = Source(name=f"{brief.company} investor relations", url=url, reference=ref,
                                retrieved_at=now(), listing=brief.ticker, reporting_basis="standalone")
                result.record(dict(ticker=brief.ticker, reference=ref, end=end, frequency="quarterly",
                                   reporting_basis="standalone", metrics={p.metric: str(p.value) for p in points},
                                   units={p.metric: p.unit for p in points}), source, ref,
                              period=period, observations=points)
            if len(parts) > 1:
                break
    return result


def extract_document(data: bytes, url: str, brief: ResearchBrief, focus: Focus) -> Result:
    result = Result()
    if data.startswith(b"%PDF") and focus == "results":
        from app.workflow.requirements import is_bank
        if is_bank(brief):
            release = _bank_release(data, url, brief)
            if release.data:
                return release
    for title, published, page, text, tables in _pages(data):
        if (published >= min(brief.as_of, date.today()) or (brief.as_of - published).days > 475 or
                not mentions_company(title, brief.company, brief.ticker)):
            break
        for idx, table in enumerate(tables if focus in {"results", "segments"} else [], 1):
            rows = [[" ".join(x.split()) for x in row if x and x.strip() and x.strip() != "$"] for row in table]
            rows = [row for row in rows if row]
            groups = {}
            for basis, point in _table(rows, published, brief.currency):
                groups.setdefault((basis, point.period.label, point.period.end), []).append(point)
            for (basis, label, end), points in groups.items():
                if len({p.metric for p in points}) != len(points) or (brief.as_of-end).days > 900:
                    continue
                ref = f"Page {page}, table {idx}, {basis}, {label} ended {end}"
                source = Source(name=f"{brief.company} investor relations", url=url, published_on=published,
                                retrieved_at=now(), listing=brief.ticker, reference=ref, reporting_basis=basis)
                result.record(dict(ticker=brief.ticker, reference=ref, published_on=published,
                                   metrics={p.metric: str(p.value) for p in points},
                                   units={p.metric: p.unit for p in points},
                                   currency=next((p.unit for p in points if p.unit in {"USD", "INR"}), None)),
                              source, ref, period=points[0].period, observations=points)
        sector = profile(brief)
        for line in text.splitlines():
            if sum("passage" in row for row in result.data) >= 3:
                break
            line = " ".join(line.split())
            if (not 45 <= len(line) <= 560 or not (re.search(PATTERNS[focus], line, re.I)
                    or sector and any(m.lower() in line.lower() for m in sector.metrics))
                    or detect_prompt_injection(line)):
                continue
            source = Source(name=f"{brief.company} investor relations", url=url, published_on=published,
                            retrieved_at=now(), listing=brief.ticker, reference=f"Page {page}, {focus}")
            result.record(dict(ticker=brief.ticker, published_on=published, passage=line, page=page),
                          source, f"{brief.company} · {line}")
            if focus == "events":
                attach_event(result, official=True)

        if len(result.data) >= 10:
            break
    return result


def _link_rank(label: str) -> tuple[int, int, int]:
    # Use URL dates for navigation only. Document contents determine eligibility.
    years = re.findall(r"(?<!\d)(20\d{2})(?!\d)", label)
    quarter = re.search(r"(?:quarter[-_/ ]?|q)([1-4])\b", label, re.I)
    if re.search(r"quarterly.results|financial.results|earnings.release|results.presentation", label, re.I):
        group = 0
    elif re.search(r"press.release|news.release|financial.reporting|quarterly|investor.presentation", label, re.I):
        group = 1
    elif re.search(r"financial.reporting|investor|shareholder|/ir(?:/|$)|financial.statement", label, re.I):
        group = 2
    else:
        group = 3
    return group, -int(max(years, default="0")), -int(quarter[1] if quarter else "0")


def _exchange_document(url, ticker):
    """Accept only issuer-linked, HTTPS PDF attachments on the listing's exchange."""
    if not _authorized(url, {"nseindia.com", "bseindia.com"}):
        return False
    target = urlsplit(url)
    if not target.path.lower().endswith(".pdf"):
        return False
    return (
        ticker.endswith(".NS") and target.hostname in {"nsearchives.nseindia.com", "archives.nseindia.com"}
        and target.path.startswith("/corporate/")
        or ticker.endswith(".BO") and target.hostname == "www.bseindia.com"
        and target.path.startswith(("/xml-data/corpfiling/AttachLive/", "/xml-data/corpfiling/AttachHis/"))
    )


def bind_documents(brief: ResearchBrief, config: Settings):
    seeds = _seeds(brief, config)
    hosts = {_publisher(url) for url in seeds}

    def company_inv_rel(ticker: str, focus: Focus = "results") -> Result:
        """Find company-issued financial statements, disclosures and dated passages for a verified listing."""
        if ticker != brief.ticker:
            raise ValueError("Listing mismatch")
        result = Result()
        if not hosts:
            result.missing("issuer documents", "No verified investor relations domain for this listing")
            return result
        queue = list(seeds)
        seen = set()
        discovered = False
        fallback = None
        downloaded = 0
        for _ in range(4):
            if not queue and not discovered and config.tavily_api_key.get_secret_value():
                discovered = True
                try:
                    hits = discover(config, f'"{brief.company[:100]}" {focus} financial results press release',
                                    brief.as_of - timedelta(days=460), brief.as_of, tuple(sorted(hosts)))
                    queue.extend(row["url"] for row in hits if isinstance(row, dict)
                                 and isinstance(row.get("url"), str) and row["url"] not in seen
                                 and _authorized(row["url"], hosts))
                except (RuntimeError, httpx.HTTPError, ValueError, KeyError, TypeError):
                    pass
            if not queue:
                break
            url = queue.pop(0)
            exchange = _exchange_document(url, ticker)
            if url in seen or not (exchange or _authorized(url, hosts)):
                continue
            seen.add(url)
            try:
                url, data = _download(url, {_publisher(url)} if exchange else hosts, config)
                if exchange and (not _exchange_document(url, ticker) or not data.startswith(b"%PDF")):
                    continue
                downloaded += 1
                seen.add(url)
                doc = extract_document(data, url, brief, focus)
                if exchange:
                    for item in doc.evidence:
                        item.source.name = ("NSE" if ticker.endswith(".NS") else "BSE") + " issuer announcement"
                if doc.data and focus == "segments":
                    if any(p.metric.startswith("Segment ") for item in doc.evidence for p in item.observations):
                        return doc
                    fallback = fallback or doc
                elif doc.data and focus == "results" and not any(item.observations for item in doc.evidence):
                    fallback = fallback or doc
                elif doc.data:
                    return doc
                if not data.startswith(b"%PDF"):
                    page = BeautifulSoup(data, "html.parser")
                    links = {}
                    for anchor in page.select("a[href]")[:1500]:
                        try:
                            dest = urljoin(url, anchor["href"]).split("#", 1)[0]
                        except ValueError:
                            continue
                        if dest in seen or not (_authorized(dest, hosts) or _exchange_document(dest, ticker)):
                            continue
                        label = f"{anchor.get_text(' ', strip=True)} {anchor.get('title', '')} {dest}"
                        if re.search(r"financial.results|quarterly|press.release|news.release|annual.report|earnings|announcement|"
                                     r"investor|shareholder|/ir(?:/|$)|financial.statement|financial.reporting|supplement|presentation|segment", label, re.I):
                            preferred = {"segments": "segment|presentation|annual.report|supplement",
                                         "events": "announcement|press.release|news.release",
                                         "risks": "annual.report|disclosures|risk.factor"}.get(focus)
                            links[dest] = (0 if preferred and re.search(preferred, label, re.I) else 1,
                                           0 if urlsplit(dest).path.lower().endswith(".pdf") else 1,
                                           *_link_rank(label))
                    queue = list(dict.fromkeys([*sorted(links, key=links.get)[:2], *queue]))
            except (ValueError, KeyError, httpx.HTTPError, httpx.InvalidURL, ArithmeticError, OSError):
                continue
        if fallback:
            item = "segment figures" if focus == "segments" else "financial tables"
            fallback.missing(item, f"Dated issuer disclosures did not contain verifiable {item}")
            return fallback
        reason = ("No recent dated disclosure with matching issuer and requested information was found"
                  if downloaded else "The verified issuer documents could not be downloaded")
        result.missing("issuer documents", reason)
        return result

    return as_tool(company_inv_rel)
