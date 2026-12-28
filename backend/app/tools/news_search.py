"""Company news from Yahoo and optional Finnhub feeds."""

from datetime import date, datetime, timezone
from ipaddress import ip_address
import re
from urllib.parse import urlsplit

from app.agents.guardrails import detect_prompt_injection

from pydantic import ValidationError

from app.core.config import get_settings
from app.models.evidence import Source
from app.tools.news_events import attach_event
from app.tools.market_data import Result, fetch, finnhub, finnhub_symbol, now, symbol, timestamp, yf


def news_search(ticker: str, start: date, end: date) -> Result:
    """Find company headlines published within inclusive UTC dates. Yahoo returns recent items."""
    ticker = symbol(ticker)
    if start > end:
        raise ValueError("Invalid date range")
    result = Result()
    feeds = {
        "Yahoo Finance": fetch(
            result, "Yahoo news", lambda: yf.Ticker(ticker).get_news(count=100)
        )
    }
    if finnhub_symbol(ticker) and get_settings().finnhub_api_key.get_secret_value():
        feeds["Finnhub"] = fetch(
            result,
            "Finnhub news",
            lambda: finnhub(
                "company-news",
                ticker,
                **{"from": start.isoformat(), "to": end.isoformat()},
            ),
        )
    seen, headlines = set(), set()
    for provider, articles in feeds.items():
        if not isinstance(articles, list):
            result.missing(provider, "No article list in response")
            continue
        for article in articles[:500]:
            try:
                item = article.get("content") or article
                headline = (item.get("headline") or item.get("title") or "").strip()
                url = (
                    (item.get("canonicalUrl") or {}).get("url")
                    or (item.get("clickThroughUrl") or {}).get("url")
                    or item.get("url")
                    or item.get("link")
                )
                publisher = (
                    (item.get("provider") or {}).get("displayName")
                    or item.get("publisher")
                    or item.get("source")
                )
                published = timestamp(
                    item.get("datetime") or item.get("providerPublishTime")
                )
                if item.get("pubDate"):
                    published = datetime.fromisoformat(item["pubDate"])
                if not published or not published.tzinfo or not headline or not url:
                    raise ValueError("Incomplete article")
                host = urlsplit(url)
                if (host.scheme not in {"https", "http"} or not host.hostname or host.username is not None
                        or "." not in host.hostname or host.hostname.endswith((".local", ".localhost", ".internal"))
                        or detect_prompt_injection(headline) or len(headline) > 600):
                    raise ValueError("Unsafe article")
                try:
                    address = ip_address(host.hostname)
                except ValueError:
                    address = None
                if address and not address.is_global:
                    raise ValueError("Private URL")
                published = published.astimezone(timezone.utc)
                if not start <= published.date() <= end:
                    continue
                source = Source(
                    name=publisher or provider,
                    url=url,
                    retrieved_at=now(),
                    published_at=published,
                    reference=provider, listing=ticker,
                )
            except (ValueError, TypeError, AttributeError, ValidationError):
                result.missing(provider, "Malformed or incomplete article")
                continue
            key = str(source.url).split("#")[0]
            signature = " ".join(re.findall(r"\w+", headline.casefold()))
            if key in seen or not signature or signature in headlines:
                continue
            seen.add(key)
            headlines.add(signature)
            result.record(
                {
                    "ticker": ticker,
                    "headline": headline,
                    "summary": item.get("summary"),
                    "publisher": publisher,
                    "url": str(source.url),
                    "published_at": published,
                    "retrieved_at": source.retrieved_at,
                    "provider": provider,
                },
                source,
                headline,
            )
            attach_event(result, summary=item.get("summary"))
    if not result.data:
        result.missing("news", "No matching articles in available feeds")
    result.data.sort(key=lambda row: row["published_at"], reverse=True)
    return result
