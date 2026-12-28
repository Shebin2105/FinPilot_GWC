"""Equity quotes and daily bars. Provider timestamps are distinct from retrieval time."""

import math
import re
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from datetime import date, datetime, timezone
from urllib.parse import quote
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
import yfinance as yf
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.core.execution import execution_context
from app.models.evidence import Evidence, FinancialObservation, FinancialPeriod, Source
from app.models.schemas import ResearchError, UnavailableData
from app.tools.sessions import exchange_zone, quote_status, session_for

POOL = ThreadPoolExecutor(max_workers=8)
MARKET_INDICES = {"^GSPC", "^IXIC", "^DJI", "^NSEI", "^BSESN", "^NSEBANK"}


def now():
    return datetime.now(timezone.utc)


def symbol(ticker: str) -> str:
    value = ticker.strip().upper()
    if value not in MARKET_INDICES and not re.fullmatch(r"[A-Z0-9][A-Z0-9.-]{0,19}", value):
        raise ValueError("Invalid equity ticker")
    return value


def finnhub_symbol(ticker: str) -> bool:
    # Yahoo's Indian listing suffixes and index symbols are provider-specific.
    return ticker not in MARKET_INDICES and not ticker.endswith((".NS", ".BO"))


def exchange_date(value: datetime, zone: str | None) -> date:
    try:
        return value.astimezone(ZoneInfo(zone)).date() if zone else value.date()
    except (ValueError, ZoneInfoNotFoundError):
        return value.date()


def number(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        if hasattr(value, "item"):
            value = value.item()
        if not math.isfinite(float(value)):
            return None
        return value if isinstance(value, int) else float(value)
    except (TypeError, ValueError, OverflowError):
        return None


class Result(BaseModel):
    # Quote companion for the market API only. Do not pass undated reference
    # prices into agent tool payloads or the research evidence registry.
    previous_close: float | None = Field(default=None, exclude=True, gt=0, allow_inf_nan=False)
    data: list[dict] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    errors: list[ResearchError] = Field(default_factory=list)
    unavailable_data: list[UnavailableData] = Field(default_factory=list)

    def missing(self, item, reason="Provider returned no usable value"):
        self.unavailable_data.append(UnavailableData(item=item, reason=reason))

    def record(self, row, source, observation, period=None, **details):
        evidence = Evidence(
            evidence_id=uuid4().hex,
            source=source,
            observation=observation,
            period=period,
            **details,
        )
        self.evidence.append(evidence)
        self.data.append(dict(row, evidence_id=evidence.evidence_id))


def fetch(result, stage, operation):
    """Limit caller wait even for yfinance methods without a timeout parameter."""
    execution = execution_context.get()
    cfg = execution.config if execution else get_settings()
    provider = "Finnhub" if "finnhub" in stage.lower() else "Yahoo"
    for attempt in range(cfg.data_retries + 1):
        if execution and not execution.allow_data_request(provider):
            result.errors.append(ResearchError(stage=stage, code="data_budget_exhausted",
                                               message="Data request allowance exhausted", occurred_at=now()))
            return None
        future = POOL.submit(copy_context().run, operation)
        try:
            timeout = min(cfg.data_timeout_seconds, execution.remaining_seconds()) if execution else cfg.data_timeout_seconds
            return future.result(timeout=timeout)
        except Exception as exc:  # noqa: BLE001 - isolate third-party failures without leaking credentials
            future.cancel()
            status = getattr(getattr(exc, "response", None), "status_code", None)
            limited = status == 429 or "RateLimit" in type(exc).__name__
            code = "rate_limit" if limited else type(exc).__name__
            retryable = limited or status is None or status >= 500
            if (
                retryable
                and not limited
                and not isinstance(exc, TimeoutError)
                and attempt < cfg.data_retries
            ):
                continue
            result.errors.append(
                ResearchError(
                    stage=stage,
                    code=code,
                    message="Provider request failed",
                    occurred_at=now(),
                    retryable=retryable,
                )
            )
            return None


def finnhub(path, ticker, **params):
    execution = execution_context.get()
    cfg = execution.config if execution else get_settings()
    query = {**params}
    if ticker:
        query["symbol"] = ticker
    response = httpx.get(
        "https://finnhub.io/api/v1/" + path,
        params=query,
        timeout=cfg.data_timeout_seconds,
        headers={"X-Finnhub-Token": cfg.finnhub_api_key.get_secret_value()},
    )
    response.raise_for_status()
    payload = response.json()
    if isinstance(payload, dict) and payload.get("error"):
        raise ValueError("Finnhub error")
    return payload


def yahoo(ticker, page=""):
    return Source(
        name="Yahoo Finance", listing=ticker,
        url=f"https://finance.yahoo.com/quote/{quote(ticker)}/{page}",
        retrieved_at=now(),
    )


def timestamp(value):
    try:
        # yfinance may format trading boundaries as timezone-aware pandas Timestamps.
        if isinstance(value, datetime):
            return value.astimezone(timezone.utc) if value.tzinfo and value.utcoffset() is not None else None
        return (
            datetime.fromtimestamp(float(value), timezone.utc)
            if float(value) > 0
            else None
        )
    except (TypeError, ValueError, OSError, OverflowError):
        return None


def market_data(ticker: str) -> Result:
    """Get company, latest available quote, currency, exchange, market cap and volume."""
    ticker = symbol(ticker)
    result = Result()
    info = fetch(result, "Yahoo quote", lambda: yf.Ticker(ticker).info) or {}
    if not isinstance(info, dict):
        info = {}
    if info.get("symbol") and str(info["symbol"]).strip().upper() != ticker:
        result.missing("Listing", "Yahoo returned a different security")
        info = {}
    price = number(info.get("regularMarketPrice"))
    values = {
        "company": info.get("longName") or info.get("shortName"),
        "price": price if price is not None else number(info.get("currentPrice")),
        "volume": number(info.get("regularMarketVolume")),
        "market_cap": number(info.get("marketCap")),
        "currency": info.get("currency"),
        "exchange": info.get("fullExchangeName") or info.get("exchange"),
        "exchange_timezone": info.get("exchangeTimezoneName"),
        "market_state": info.get("marketState"),
        "sector": info.get("sector"),
        "industry": info.get("industry"),
    }
    if values["company"] and str(info.get("symbol", "")).strip().upper() == ticker:
        values["issuer_sites"] = [site.strip() for site in (info.get("irWebsite"), info.get("website"))
                                  if isinstance(site, str) and 0 < len(site) <= 1024]
    if values["price"] is not None and values["price"] <= 0:
        values["price"] = None
    venue = values["exchange"]
    values["exchange_timezone"] = values["exchange_timezone"] or exchange_zone(venue)
    quote_currency = values["currency"]
    if any(values[k] is not None for k in ("company", "price", "volume", "market_cap", "currency", "exchange")):
        delay = number(info.get("exchangeDataDelayedBy"))
        as_of = timestamp(info.get("regularMarketTime"))
        basis = quote_status(venue, values["exchange_timezone"], as_of, now()) if as_of else "undated"
        if basis not in {"snapshot", "close"}:
            result.missing("Quote eligibility", f"Yahoo price session is {basis}. No current valuation inputs were accepted.")
        if basis in {"stale", "future", "closed", "outside", "undated"} or (
            venue and basis == "unconfirmed" and (now() - as_of).days > 0
        ):
            values.update(price=None, volume=None, market_cap=None)
            price = None
        timing = "unknown"
        if values["price"] is None or (venue and basis == "unconfirmed"):
            timing = "unavailable" if values["price"] is None else "unknown"
        elif as_of and delay is not None and delay > 0:
            timing = "delayed"
        elif as_of and delay == 0 and price is not None:
            if (
                info.get("marketState") == "REGULAR"
                and 0 <= (now() - as_of).total_seconds() <= 60
            ):
                timing = "live"
            elif info.get("marketState") == "CLOSED":
                timing = "historical"
        previous = number(info.get("regularMarketPreviousClose"))
        if (values["price"] is not None and price is not None and previous and previous > 0
                and as_of and quote_currency and str(info.get("symbol", "")).strip().upper() == ticker):
            result.previous_close = previous
        session_close = (
            info.get("marketState") in {"CLOSED", "PRE", "POST", "PREPRE", "POSTPOST"}
            and delay == 0 and price is not None and basis == "close"
        )
        result.record(
            dict(
                values,
                ticker=ticker,
                timing=timing,
                session_status=basis,
                delay_minutes=delay,
                as_of=as_of,
            ),
            yahoo(ticker).model_copy(update={"listing": ticker}),
            f"{ticker} quote and profile, cap in currency units, volume in shares",
            observations=[
                FinancialObservation(
                    metric=metric, value=value, unit=unit,
                    period=FinancialPeriod(end=exchange_date(as_of, values["exchange_timezone"]), label="quote date"), as_of=as_of,
                    price_basis=("session_close" if session_close else "snapshot") if metric == "Quote price" else None,
                )
                for metric, value, unit in (
                    ("Quote price", values["price"], values["currency"]),
                    ("Market capitalization", values["market_cap"], values["currency"]),
                    ("Enterprise value", number(info.get("enterpriseValue")), values["currency"]),
                    ("Provider beta", number(info.get("beta")), "x"),
                    ("Trailing P/E", number(info.get("trailingPE")), "x"),
                    ("Forward P/E", number(info.get("forwardPE")), "x"),
                    ("PEG", number(info.get("trailingPegRatio")), "x"),
                    ("Trailing EPS", number(info.get("trailingEps")), f"{quote_currency}/share"
                     if quote_currency and info.get("financialCurrency") == quote_currency else None),
                    ("Forward EPS", number(info.get("forwardEps")), f"{quote_currency}/share"
                     if quote_currency and info.get("financialCurrency") == quote_currency else None),
                    ("Book value per share", number(info.get("bookValue")), f"{quote_currency}/share"
                     if quote_currency and info.get("financialCurrency") == quote_currency else None),
                    ("Trailing P/S", number(info.get("priceToSalesTrailing12Months")), "x"),
                    ("Price / book", number(info.get("priceToBook")), "x"),
                    ("EV/EBITDA", number(info.get("enterpriseToEbitda")), "x"),
                )
                if as_of and basis in {"snapshot", "close"} and value is not None and value > 0 and unit
            ],
        )
    if finnhub_symbol(ticker) and get_settings().finnhub_api_key.get_secret_value() and any(
        values[k] is None for k in ("price", "company", "exchange", "currency", "market_cap")
    ):
        for path in ("stock/profile2", "quote"):
            raw = (
                fetch(
                    result, "Finnhub " + path, lambda path=path: finnhub(path, ticker)
                )
                or {}
            )
            if not isinstance(raw, dict):
                continue
            if path == "quote":
                as_of = timestamp(raw.get("t"))
                price = number(raw.get("c"))
                if not as_of or price is None or price <= 0:
                    continue
                basis = quote_status(venue, exchange_zone(venue), as_of, now())
                if basis not in {"snapshot", "close"}:
                    result.missing("Quote eligibility", f"Finnhub price session is {basis}")
                    if venue or basis == "future":
                        continue
                fields = {
                    "price": price,
                    "as_of": as_of,
                    "session_status": basis,
                    "currency": quote_currency if basis in {"snapshot", "close"} else None,
                    "exchange_timezone": exchange_zone(venue),
                    "timing": "unknown",
                }
            else:
                if raw.get("ticker") and str(raw["ticker"]).upper() != ticker:
                    result.missing("Listing", "Finnhub returned a different security")
                    break
                if quote_currency and raw.get("currency") and quote_currency != raw["currency"]:
                    result.missing("Listing", "Providers disagree on quotation currency")
                    break
                quote_currency = quote_currency or raw.get("currency")
                venue = venue or raw.get("exchange")
                cap = number(raw.get("marketCapitalization"))
                fields = {
                    "company": raw.get("name"),
                    "currency": raw.get("currency"),
                    "exchange": raw.get("exchange"),
                    "market_cap": float(cap) * 1_000_000 if cap is not None else None,
                }
                if raw.get("name") and str(raw.get("ticker", "")).strip().upper() == ticker:
                    site = raw.get("weburl")
                    if isinstance(site, str) and 0 < len(site) <= 1024:
                        fields["issuer_sites"] = [site.strip()]
            if any(v is not None for v in fields.values()):
                source = Source(
                    name="Finnhub",
                    url="https://finnhub.io/api/v1/" + path,
                    reference=ticker,
                    retrieved_at=now(),
                    listing=ticker,
                )
                result.record(
                    dict(fields, ticker=ticker),
                    source,
                    f"{ticker} {path}, cap in currency units",
                    observations=[FinancialObservation(
                        metric="Quote price", value=price, unit=quote_currency, as_of=as_of, price_basis="snapshot",
                        period=FinancialPeriod(end=exchange_date(as_of, exchange_zone(venue)), label="quote date"),
                    )] if path == "quote" and fields.get("currency") else [],
                )
    for field in values:
        if not any(row.get(field) is not None for row in result.data):
            result.missing(field)
    return result


def fallback_history(result, ticker, start, end):
    if not finnhub_symbol(ticker) or not get_settings().finnhub_api_key.get_secret_value():
        return
    params = {
        "resolution": "D",
        "from": int(
            datetime.combine(start, datetime.min.time(), timezone.utc).timestamp()
        ),
        "to": int(datetime.combine(end, datetime.min.time(), timezone.utc).timestamp())
        - 1,
    }
    raw = fetch(
        result, "Finnhub candles", lambda: finnhub("stock/candle", ticker, **params)
    )
    if not isinstance(raw, dict) or raw.get("s") != "ok":
        return
    keys = ("open", "high", "low", "close", "volume")
    bars = []
    for index, epoch in enumerate(raw.get("t") or []):
        instant = timestamp(epoch)
        if not instant or not start <= instant.date() < end or instant.date() >= now().date():
            continue
        bar = {}
        for key in keys:
            values = raw.get(key[0]) or []
            bar[key] = number(values[index]) if index < len(values) else None
        if None in bar.values():
            result.missing(str(instant.date()), "Incomplete Finnhub bar")
        bars.append(dict(bar, date=instant.date()))
    if bars:
        bars.sort(key=lambda bar: bar["date"])
        source = Source(
            name="Finnhub",
            url="https://finnhub.io/api/v1/stock/candle",
            reference=ticker,
            retrieved_at=now(),
        )
        result.missing("currency", "Finnhub candle response lacks currency")
        result.missing("Trading dates", "Finnhub candle exchange calendar and adjustment basis are unconfirmed")
        result.record(
            {
                "ticker": ticker,
                "timing": "historical",
                "currency": None,
                "volume_unit": "shares",
                "bars": bars,
            },
            source,
            f"{ticker} daily OHLCV",
            FinancialPeriod(start=bars[0]["date"], end=bars[-1]["date"]),
        )


def weekday_exchange(exchange: str | None) -> bool:
    return bool(exchange and re.search(
        r"\b(?:NASDAQ\w*|NMS|NGM|NCM|NYSE|NYQ|ASE|PCX|LSE|LONDON|NSE|BSE|NSI|BOM|TOKYO|JPX|ASX|TORONTO|TSX)\b",
        exchange, re.I,
    ))


def historical_prices(ticker: str, start: date, end: date) -> Result:
    """Get daily unadjusted OHLCV from start inclusive to end exclusive."""
    ticker = symbol(ticker)
    if end <= start:
        raise ValueError("End must follow start")
    result = Result()
    asset = yf.Ticker(ticker)
    frame = fetch(
        result,
        "Yahoo history",
        lambda: asset.history(
            start=start,
            end=end,
            auto_adjust=False,
            timeout=get_settings().data_timeout_seconds,
        ),
    )
    if frame is None or frame.empty:
        fallback_history(result, ticker, start, end)
        if not result.data:
            result.missing("OHLCV")
        return result
    metadata = fetch(result, "Yahoo currency", lambda: asset.history_metadata) or {}
    # Read only the required keys. Materializing yfinance's lazy HistoryMetadata
    # can trigger a second intraday request for tradingPeriods.
    if not isinstance(metadata, Mapping) or (
        metadata.get("symbol") and str(metadata["symbol"]).strip().upper() != ticker
    ):
        result.missing("Listing", "Unable to validate historical security identity")
        return result
    currency = metadata.get("currency")
    if not currency:
        result.missing("currency")
    by_day = {}
    disputed = set()
    exchange = metadata.get("exchangeName") or metadata.get("fullExchangeName")
    # Yahoo may identify a benchmark by its publisher rather than its session calendar.
    if ticker == "^GSPC" and currency == "USD" and exchange in {"SNP", "S&P Indices"}:
        exchange = "NYSE"
    if ticker == "^NSEI" and currency == "INR" and exchange in {"NSI", "NSE", "NSE Indices"}:
        exchange = "NSE"
    current = now()
    zone = metadata.get("exchangeTimezoneName") or exchange_zone(exchange)
    if zone and exchange_zone(exchange) and zone != exchange_zone(exchange) and (
        exchange_zone(exchange), zone
    ) not in (("Asia/Kolkata", "Asia/Calcutta"), ("America/New_York", "US/Eastern")):
        result.missing("Trading dates", "Exchange timezone does not match the listing")
        return result
    trading_day = exchange_date(current, zone)
    regular = (metadata.get("currentTradingPeriod") or {}).get("regular") or {}
    regular_open, regular_end = timestamp(regular.get("start")), timestamp(regular.get("end"))
    unfinished = False
    unconfirmed = False
    actions = {}
    for index, row in frame.sort_index().iterrows():
        day = exchange_date(index, zone) if index.tzinfo and zone else index.date()
        session = session_for(exchange, day)
        if not start <= day < end or day > trading_day or session.status == "closed":
            result.missing("Trading dates", "Excluded a bar outside the requested window or on a closed session")
            continue
        if session.status == "unconfirmed":
            unconfirmed = True
        if session.closes and session.closes > current:
            unfinished = True
            continue
        if day == trading_day and not (
            regular_open and regular_end and exchange_date(regular_open, zone) == day
            and exchange_date(regular_end, zone) == day and regular_open < regular_end <= current
            and (not session.closes or regular_end >= session.closes)
        ):
            unfinished = True
            continue
        bar = {
            key.lower(): number(row.get(key))
            for key in ("Open", "High", "Low", "Close", "Volume")
        }
        if None in bar.values():
            result.missing(f"OHLCV {day}", "Incomplete bar")
        if bar["volume"] is not None and bar["volume"] < 0:
            bar["volume"] = None
            result.missing(f"Volume {day}", "Negative volume excluded")
        if bar["close"] is None or bar["close"] <= 0:
            continue
        if day in by_day and bar != by_day[day]:
            disputed.add(day)
            result.missing(f"OHLCV {day}", "Conflicting duplicate daily bars")
        values = (number(row.get("Dividends")), number(row.get("Stock Splits")))
        actions[day] = values if day not in actions or actions[day] == values else (None, None)
        by_day[day] = bar
    bars = [dict(bar, date=day) for day, bar in by_day.items() if day not in disputed]
    if unconfirmed:
        result.missing("Trading dates", "Provider daily bars include dates outside confirmed exchange calendar coverage")
    if not bars:
        fallback_history(result, ticker, start, end)
        if unfinished and not result.data:
            result.missing("Trading dates", "No completed daily close was available in the requested period")
        return result
    selected = [bars[0], bars[-1]] if len(bars) > 1 else bars
    distributions = []
    actions_complete = True
    if not unconfirmed and currency and ticker not in MARKET_INDICES:
        for bar in bars:
            day = bar["date"]
            dividend, split = actions[day]
            for name, value, unit in (
                ("Cash dividend per share", dividend, f"{currency}/share"),
                ("Stock split ratio", split, "x"),
            ):
                if value is None or value < 0:
                    actions_complete = False
                elif value > 0:
                    distributions.append(FinancialObservation(
                        metric=name, value=value, unit=unit, period=FinancialPeriod(end=day, label="daily"),
                    ))
        if actions_complete:
            distributions.append(FinancialObservation(
                metric="Recorded distributions and splits", value=len(distributions), unit="count",
                period=FinancialPeriod(start=bars[0]["date"], end=bars[-1]["date"], label="daily"),
                method="Count of positive dividend and split entries on returned sessions. Bonus issues are not separately identified.",
                operands={"sessions checked": len(bars), "positive entries": len(distributions)},
            ))
    result.record(
        {
            "ticker": ticker,
            "timing": "historical",
            "session_status": "unconfirmed" if unconfirmed else "confirmed",
            "adjustment": "unadjusted",
            "currency": currency,
            "volume_unit": "shares",
            "bars": bars,
        },
        yahoo(ticker, "history/").model_copy(update={"listing": ticker}),
        f"{ticker} daily OHLCV",
        FinancialPeriod(start=bars[0]["date"], end=bars[-1]["date"]),
        assumptions=["Unadjusted daily prices. Exchange calendar coverage is incomplete."] if unconfirmed else [],
        price_bars=[
            {**bar, "volume": bar["volume"] if bar["volume"] is not None and bar["volume"] >= 0 else None}
            for bar in bars[-400:]
        ] if currency else [],
        observations=[
            FinancialObservation(metric=metric, value=value, unit=unit,
                                 period=FinancialPeriod(end=bar["date"], label="daily"),
                                 price_basis="session_close" if metric == "Unadjusted closing price" and not unconfirmed else None)
            for bar in selected
            for metric, value, unit in (
                ("Unadjusted closing price", bar["close"], currency),
                ("Daily trading volume", bar["volume"], "shares"),
            )
            if value is not None and unit
        ] + distributions,
    )
    return result


def resolve_company(query: str, max_results: int = 5) -> Result:
    """Search Yahoo Finance (with Finnhub fallback) to resolve company names and tickers."""
    cleaned = (query or "").strip()
    if not cleaned or len(cleaned) > 120:
        raise ValueError("Company search query must be 1 to 120 characters")
    limit = max(1, min(int(max_results), 10))
    cfg = get_settings()
    result = Result()
    seen: set[str] = set()

    search_obj = fetch(
        result,
        "Yahoo search",
        lambda: yf.Search(
            cleaned,
            max_results=limit,
            news_count=0,
            lists_count=0,
            include_cb=False,
            timeout=cfg.data_timeout_seconds,
        ),
    )
    quotes = getattr(search_obj, "quotes", None) if search_obj is not None else None
    if isinstance(quotes, list):
        for item in quotes:
            if not isinstance(item, dict):
                continue
            raw_sym = str(item.get("symbol") or "").strip()
            try:
                ticker = symbol(raw_sym)
            except ValueError:
                continue
            if ticker in seen:
                continue
            quote_type = item.get("quoteType")
            if quote_type and str(quote_type).upper() not in {
                "EQUITY",
                "ETF",
                "MUTUALFUND",
                "INDEX",
            }:
                continue
            seen.add(ticker)
            company = item.get("longname") or item.get("shortname")
            exchange = item.get("exchDisp") or item.get("exchange")
            source = Source(
                name="Yahoo Finance",
                url=f"https://finance.yahoo.com/quote/{quote(ticker)}/",
                reference=f"search:{cleaned}",
                retrieved_at=now(),
            )
            result.record(
                {
                    "ticker": ticker,
                    "company": company,
                    "exchange": exchange,
                    "currency": item.get("currency"),
                    "quote_type": quote_type,
                    "source": "Yahoo Finance",
                },
                source,
                f"Company search match for '{cleaned}': {ticker}",
            )
            if len(result.data) >= limit:
                break

    if not result.data and cfg.finnhub_api_key.get_secret_value():
        raw = fetch(result, "Finnhub search", lambda: finnhub("search", "", q=cleaned)) or {}
        matches = raw.get("result") if isinstance(raw, dict) else None
        if isinstance(matches, list):
            for item in matches:
                if not isinstance(item, dict):
                    continue
                raw_sym = str(item.get("symbol") or "").strip()
                try:
                    ticker = symbol(raw_sym)
                except ValueError:
                    continue
                if ticker in seen:
                    continue
                seen.add(ticker)
                source = Source(
                    name="Finnhub",
                    url="https://finnhub.io/api/v1/search",
                    reference=f"search:{cleaned}",
                    retrieved_at=now(),
                )
                result.record(
                    {
                        "ticker": ticker,
                        "company": item.get("description"),
                        "exchange": item.get("exchange"),
                        "currency": None,
                        "quote_type": item.get("type"),
                        "source": "Finnhub",
                    },
                    source,
                    f"Company search match for '{cleaned}': {ticker}",
                )
                if len(result.data) >= limit:
                    break

    if not result.data:
        result.missing("company_match", f"No matching securities found for '{cleaned}'")
    return result
