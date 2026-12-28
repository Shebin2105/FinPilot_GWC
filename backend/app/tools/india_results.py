"""Offline, operator-approved NSE/BSE Ind AS XBRL results.

Place a per-listing manifest (e.g. EXAMPLE.NS.json) beside its <sha256>.xml
instances. Each entry pins the exchange file link, broadcast day, reporting
end, entity identifier and taxonomy. The manifest is trusted configuration,
never accepted from a model or an HTTP upload. No URLs are fetched here.
"""
from datetime import date, timedelta
from decimal import Decimal
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree as ET

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.models.evidence import Evidence, FinancialObservation, FinancialPeriod, Source
from app.models.schemas import ResearchError
from app.tools.market_data import Result, now


_INSTANCE = "{http://www.xbrl.org/2003/instance}"
_EXCHANGES = {
    "NS": ("NSE", {"NSI", "NSE", "XNSE", "NSE INDIA", "NATIONAL STOCK EXCHANGE OF INDIA"},
           {"nsearchives.nseindia.com", "nsearchives.nseindia.in", "archives.nseindia.com"}),
    "BO": ("BSE", {"BSE", "BOM", "XBOM", "BSE INDIA", "BOMBAY STOCK EXCHANGE"},
           {"www.bseindia.com", "www.bseindia.in"}),
}
_FACTS = {
    "RevenueFromOperations": ("Revenue", "revenue", "income", "Total Revenue"),
    "ProfitLoss": ("Net income", "net_income", "income", "Net Income"),
    "CashFlowsFromUsedInOperatingActivities": ("Operating cash flow", "operating_cash_flow",
                                                "cash_flow", "Operating Cash Flow"),
    "Assets": ("Total assets", "assets", "balance", "Total Assets"),
    "CashAndCashEquivalents": ("Cash and equivalents", "cash", "balance", "Cash And Cash Equivalents"),
}


class _Concept(BaseModel):
    """Operator-reviewed QName for a specific release of an exchange taxonomy."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    namespace: str = Field(min_length=1, max_length=250, pattern=r"^[^{}\s]+$")
    tag: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_.-]{0,119}$")

    @property
    def qualified(self) -> str:
        return "{" + self.namespace + "}" + self.tag


class _Filing(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    entity: str = Field(pattern=r"^[a-zA-Z0-9._-]{1,60}$")
    entity_scheme: str | None = Field(default=None, min_length=1, max_length=250)
    url: str = Field(max_length=1024, pattern=r"^https://[A-Za-z0-9.-]+/[A-Za-z0-9_./%-]+\.(xml|XML)$")
    published_on: date
    end: date
    namespace: str = Field(min_length=1, max_length=250, pattern=r"^[^{}]+$")
    symbol_tag: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,99}$")
    basis_tag: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,99}$")
    concepts: dict[str, _Concept] = Field(default_factory=dict, max_length=len(_FACTS))

    @field_validator("published_on", "end", mode="before")
    @classmethod
    def calendar_day(cls, raw):
        if not isinstance(raw, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
            raise ValueError("Calendar day required")
        return date.fromisoformat(raw)

    @field_validator("concepts")
    @classmethod
    def check_mapping(cls, mapping):
        if mapping.keys() - _FACTS.keys():
            raise ValueError("Unknown concept")
        return mapping

    def fact_names(self):
        defaults = {name: _Concept(namespace=self.namespace, tag=name) for name in _FACTS}
        resolved = defaults | self.concepts
        if len({item.qualified for item in resolved.values()}) != len(resolved):
            raise ValueError("Ambiguous concept")
        return resolved


def _unique_entries(pairs):
    data = dict(pairs)
    if len(pairs) != len(data):
        raise ValueError("Duplicate manifest property")
    return data


def _read(root: Path, filename: str, limit: int) -> bytes:
    path = root / filename
    if path.is_symlink() or path.resolve().parent != root or not path.is_file():
        raise ValueError("Unavailable file")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("File too large")
    return data


def _parse(data: bytes, entry: _Filing):
    if sha256(data).hexdigest() != entry.sha256:
        raise ValueError("Digest mismatch")
    xml = data.decode("utf-8-sig")
    if "<!DOCTYPE" in xml or "<!ENTITY" in xml or "\x00" in xml:
        raise ValueError("Unsupported declaration")
    parser = ET.iterparse(StringIO(xml), events=("start-ns", "start", "end"))
    namespaces = {}
    depth = 0
    for count, (event, item) in enumerate(parser):
        if event == "start-ns":
            prefix, uri = item
            if depth or prefix in namespaces:
                raise ValueError("Nested namespace declaration")
            namespaces[prefix] = uri
        else:
            depth += 1 if event == "start" else -1
        if count > 40000 or depth > 30:
            raise ValueError("Unsupported document complexity")
    if parser.root.tag != _INSTANCE + "xbrl":
        raise ValueError("Not an XBRL instance")
    return parser.root, namespaces


def _index(root, tag):
    nodes = root.findall(_INSTANCE + tag)
    indexed = {node.get("id"): node for node in nodes}
    if len(indexed) != len(nodes) or not all(indexed):
        raise ValueError("Missing or duplicate instance IDs")
    return indexed


def _context_periods(contexts, entry: _Filing, start: date):
    """Accept exact unsegmented group periods. Ignore dimensions and other durations."""
    x = _INSTANCE
    durations, instants, schemes, metadata = set(), set(), set(), set()
    for ref, context in contexts.items():
        if len(context.findall(x + "entity")) != 1 or len(context.findall(x + "period")) != 1:
            raise ValueError("Ambiguous context")
        entity = context.find(x + "entity")
        ids = entity.findall(x + "identifier")
        if len(ids) != 1 or len(ids[0]) or (ids[0].text or "").strip() != entry.entity:
            raise ValueError("Wrong issuer")
        scheme = ids[0].get("scheme", "").strip()
        schemes.add(scheme)
        if not scheme or (entry.entity_scheme and entry.entity_scheme != scheme) or len(schemes) > 1:
            raise ValueError("Ambiguous issuer scheme")
        if len(entity) != 1 or len(context) != 2:
            continue
        period = context.find(x + "period")
        signature = [(node.tag, (node.text or "").strip()) for node in period if not len(node)]
        if len(period) == 1 and signature == [(x + "instant", entry.end.isoformat())]:
            instants.add(ref)
        if (len(period) == len(signature) == 2 and signature[0][0] == x + "startDate"
                and signature[1] == (x + "endDate", entry.end.isoformat())):
            # Issuer metadata can use a year-to-date context ending on the same day.
            # Only the exact requested duration qualifies for monetary flows.
            if date.fromisoformat(signature[0][1]) <= entry.end:
                metadata.add(ref)
            if signature[0][1] == start.isoformat():
                durations.add(ref)
    return durations, instants, metadata | instants


def _extract(root: Path, entry: _Filing, code: str, frequency: str, result: Result):
    doc, namespaces = _parse(_read(root, entry.sha256 + ".xml", 2_000_000), entry)
    contexts = _index(doc, "context")
    units = _index(doc, "unit")
    x = _INSTANCE
    prefix = "{" + entry.namespace + "}"
    # Strict calendar quarters and fiscal years. Never substitute cumulative
    # 6/9 month flows or a segment for the standalone period of a group.
    end = entry.end
    if end.month not in (3, 6, 9, 12) or (end + timedelta(days=1)).day != 1:
        raise ValueError("Unsupported period")
    if frequency == "annual" and end.month != 3:
        return None
    start = date(end.year - 1, 4, 1) if frequency == "annual" else date(end.year, end.month - 2, 1)
    allowed, instants, current = _context_periods(contexts, entry, start)
    if not allowed:
        return None
    for tag, expected in ((entry.symbol_tag, code), (entry.basis_tag, "CONSOLIDATED")):
        metadata = doc.findall(prefix + tag)
        if not metadata or any(len(node) or node.get("contextRef") not in contexts
                               or node.get("{http://www.w3.org/2001/XMLSchema-instance}nil") in {"1", "true"}
                               or (node.text or "").strip().upper() != expected for node in metadata):
            raise ValueError("Listing or consolidation mismatch")
        if not any(node.get("contextRef") in current for node in metadata):
            raise ValueError("Listing or consolidation missing at reporting date")
    valid_units = set()
    for key, unit in units.items():
        measure = unit.findtext(x + "measure", "").strip()
        ns, _, local = measure.rpartition(":")
        if (len(unit) == 1 and not len(unit[0]) and
                namespaces.get(ns) == "http://www.xbrl.org/2003/iso4217" and local == "INR"):
            valid_units.add(key)
    period = FinancialPeriod(start=start, end=end, label=frequency)
    instant = FinancialPeriod(end=end, label=frequency)
    observations, statements, metrics = [], {}, {}
    names = entry.fact_names()
    for concept, (label, field, group, line) in _FACTS.items():
        values = {}
        for fact in doc.findall(names[concept].qualified):
            if fact.get("contextRef") not in (instants if group == "balance" else allowed):
                continue
            text = (fact.text or "").strip()
            if (fact.get("unitRef") not in valid_units or "scale" in fact.attrib or len(fact)
                    or fact.get("{http://www.w3.org/2001/XMLSchema-instance}nil") in {"1", "true"}
                    or not re.fullmatch(r"[+-]?[0-9]{1,28}(?:\.[0-9]{1,16})?", text)):
                result.missing(label, "Invalid XBRL amount or currency")
                continue
            # XBRL decimals describes precision, never a scaling factor.
            values[Decimal(text)] = text
        if len(values) > 1:
            result.missing(label, "Conflicting facts for the same issuer, period and basis")
        elif values:
            value, original = values.popitem()
            metrics[field] = value
            statements.setdefault(group, {})[line] = value
            observations.append(FinancialObservation(
                metric=label, value=value, unit="INR", period=instant if group == "balance" else period, original_unit="INR",
                original_label=names[concept].tag, original_value=original,
            ))
    return (period, observations, statements, metrics) if observations else None


def indian_financials(ticker: str, frequency: str, cutoff: date, *, exchange: str, directory: str) -> Result:
    """Select the latest eligible consolidated filings from a trusted local archive."""
    result = Result()
    ticker = ticker.upper().strip()
    code, _, suffix = ticker.rpartition(".")
    name, aliases, hosts = _EXCHANGES.get(suffix, ("", set(), set()))

    def reject(reason):
        result.missing("Indian financial statements", reason)
        if not result.errors:
            result.errors.append(ResearchError(stage="india_results", code="invalid_filing",
                                               message=reason, occurred_at=now()))

    if (not directory or not re.fullmatch(r"[A-Z0-9][A-Z0-9-]{0,16}", code)
            or (exchange or "").strip().upper() not in aliases or frequency not in {"annual", "quarterly"}):
        reject("Indian archive or verified listing unavailable")
        return result
    try:
        archive = Path(directory).resolve(strict=True)
        index = json.loads(_read(archive, ticker + ".json", 65536), object_pairs_hook=_unique_entries)
        if not isinstance(index, list) or len(index) > 24:
            raise ValueError("Index limit")
    except (OSError, ValueError, RecursionError, RuntimeError):
        reject("Indian filing index missing or invalid")
        return result

    eligible = {}
    for item in index:
        try:
            entry = _Filing.model_validate(item)
            if entry.published_on >= cutoff:
                continue
            link = urlsplit(entry.url)
            path = unquote(link.path)
            if (entry.end > entry.published_on or link.hostname not in hosts
                    or not re.fullmatch(r"/[A-Za-z0-9_./ -]+", path)
                    or {"..", "."}.intersection(path.split("/"))):
                raise ValueError("Invalid publication date or host")
            key = (entry.end, entry.published_on, entry.sha256)
            if key in eligible and eligible[key] != entry:
                reject("One file has conflicting provenance")
                return result
            eligible[key] = entry
        except ValueError:
            reject("Indian filing metadata rejected")
    if len({e.entity for e in eligible.values()}) > 1:
        reject("Multiple issuer identifiers in the listing index")
        return result
    if len({entry.sha256 for entry in eligible.values()}) != len(eligible):
        reject("One file has inconsistent period or publication metadata")
        return result
    selected = {}
    for key in sorted(eligible, reverse=True):
        entry = eligible[key]
        if entry.end in selected and selected[entry.end] > entry.published_on:
            continue
        try:
            parsed = _extract(archive, entry, code, frequency, result)
        except (OSError, ValueError, ET.ParseError, RuntimeError, OverflowError):
            reject("Rejected XBRL integrity, identity, consolidation or period")
            continue
        if not parsed:
            continue
        period, observations, statements, metrics = parsed
        selected[entry.end] = entry.published_on
        source = Source(
            name=f"{name} India", url=entry.url, retrieved_at=now(), published_on=entry.published_on,
            listing=ticker, issuer_id=entry.entity, accession=entry.sha256, form="Ind AS XBRL",
            reporting_basis="consolidated", fiscal_year=str(entry.end.year + (entry.end.month > 3)),
            fiscal_quarter=f"Q{(entry.end.month // 3 - 2) % 4 + 1}" if frequency == "quarterly" else None,
            reference=f"{ticker} consolidated {frequency} results, published {entry.published_on}",
        )
        evidence = Evidence(
            evidence_id=sha256(f"{ticker}:{frequency}:{entry.sha256}".encode()).hexdigest()[:32],
            source=source, observation=f"{ticker} consolidated {frequency} financial statements",
            period=period, observations=observations,
        )
        result.evidence.append(evidence)
        result.data.append(dict(
            evidence_id=evidence.evidence_id, ticker=ticker, frequency=frequency, end=entry.end,
            currency="INR", statements=statements, metrics=metrics, units={"monetary": "INR"},
            reporting_basis="consolidated", published_on=entry.published_on,
        ))
    if not result.data:
        result.missing("Indian financial statements", f"No eligible consolidated {frequency} filing before cutoff")
    return result
