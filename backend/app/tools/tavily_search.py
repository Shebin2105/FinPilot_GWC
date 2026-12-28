"""Bounded discovery of attributable, dated issuer news. Never fetch arbitrary search URLs."""
from datetime import date, datetime, timezone
from email.utils import parsedate_to_datetime
import re
from typing import Literal
from urllib.parse import urlsplit

import httpx

from app.agents.guardrails import detect_prompt_injection, make_error
from app.agents.observed_findings import mentions_company
from app.core.config import Settings
from app.core.execution import execution_context
from app.models.evidence import Source
from app.models.schemas import ResearchBrief
from app.tools.contracts import as_tool
from app.tools.news_events import attach_event
from app.tools.market_data import Result, now

Topic = Literal["developments", "risks", "earnings", "corporate_action", "regulation", "valuation"]
TERMS = {
    "developments": "company announcements results developments",
    "risks": "operational competition regulatory financial risks",
    "earnings": "quarterly earnings management guidance",
    "corporate_action": "demerger acquisition restructuring dividend buyback",
    "regulation": "regulation taxes GST regulatory changes",
    "valuation": "earnings outlook valuation drivers competition risks",
}


def search_topic(text: str, default: Topic = "developments") -> Topic:
    for term, topic in ((r"tax|gst|regulat", "regulation"), (r"merger|spin.off|dividend|buyback", "corporate_action"),
                        (r"earnings|guidance", "earnings")):
        if re.search(term, text, re.I):
            return topic
    return default


def _publication(raw: str) -> datetime:
    try:
        stamp = datetime.fromisoformat(raw)
    except ValueError:
        stamp = parsedate_to_datetime(raw)
    if not stamp.tzinfo:
        raise ValueError("Missing publication timezone")
    return stamp.astimezone(timezone.utc)


def _publisher(url: str) -> str:
    parts = urlsplit(url)
    host = parts.hostname or ""
    if (parts.scheme != "https" or parts.username is not None or parts.port not in (None, 443)
            or not re.fullmatch(r"[a-z0-9.-]+\.[a-z]{2,}", host)
            or host.endswith((".local", ".internal", ".localhost", ".invalid"))
            or any(c.isspace() or c == "\\" for c in url)):
        raise ValueError("Invalid publisher")
    return host.removeprefix("www.")


def discover(config: Settings, query: str, start: date, end: date, domains: tuple[str, ...] = (),
             *, article_text: bool = False) -> list:
    """One basic search, no retries. Credits admitted atomically before transport."""
    key = config.tavily_api_key.get_secret_value()
    execution = execution_context.get()
    if not key or not execution or not execution.allow_data_request("Tavily", discovery=bool(domains) and not article_text):
        raise RuntimeError("search_unavailable")
    body = dict(query=query, topic="general" if domains and not article_text else "news", search_depth="basic",
                start_date=start.isoformat(), end_date=end.isoformat(), max_results=6,
                include_answer=False, include_raw_content=False if domains and not article_text else "text", auto_parameters=False)
    if domains:
        body["include_domains"] = list(domains)
    response = httpx.post("https://api.tavily.com/search", json=body,
                          headers={"Authorization": "Bearer " + key},
                          timeout=min(config.data_timeout_seconds, execution.remaining_seconds()))
    response.raise_for_status()
    results = response.json()["results"]
    if not isinstance(results, list):
        raise ValueError("Malformed search response")
    return results[:6]


def bind_tavily(brief: ResearchBrief, config: Settings):
    def tavily_search(ticker: str, start: date, end: date, topic: Topic = "developments") -> Result:
        """Discover dated issuer headlines for a specific topic. No user details or free-form queries."""
        if ticker != brief.ticker or not start <= end <= min(brief.as_of, date.today()):
            raise ValueError("Outside mandate")
        result = Result()
        query = f'"{brief.company[:100]}" {ticker} {TERMS[topic]}'
        try:
            rows = discover(config, query, start, end)
        except (RuntimeError, httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            code = {429: "rate_limit", 401: "auth_error", 403: "auth_error"}.get(status, "search_unavailable")
            result.errors.append(make_error("tavily_search", code, "Tavily discovery unavailable"))
            return result
        seen = set()
        for row in rows:
            try:
                headline = " ".join(row["title"].split())
                url = row["url"].split("#")[0]
                host = _publisher(url)
                published = _publication(row["published_date"])
                signature = re.sub(r"\W", "", headline.casefold())
                locator = url.split("?")[0]
                if (not start <= published.date() <= end or published > now()
                        or not signature or signature in seen or locator in seen or len(headline) > 500
                        or detect_prompt_injection(headline + " " + url)
                        or not mentions_company(headline, brief.company, ticker)):
                    continue
                source = Source(name=host, url=url, published_at=published, retrieved_at=now(),
                                listing=ticker, reference="Tavily news discovery")
                result.record(dict(ticker=ticker, headline=headline, published_at=published,
                                   publisher=host, url=url, provider="Tavily"), source, headline)
                attach_event(result, raw=row.get("raw_content"), summary=row.get("content"),
                             official=host in {(urlsplit(str(site)).hostname or "").removeprefix("www.")
                                               for site in brief.issuer_sites})
                seen.update((signature, locator))
            except (ValueError, TypeError, AttributeError, KeyError, OverflowError):
                continue
        if not result.data:
            result.missing("news", "No dated issuer-specific headlines in this search")
        return result

    return as_tool(tavily_search)
