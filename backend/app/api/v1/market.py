"""Read-only market data and deterministic research visualizations."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from functools import lru_cache
from time import monotonic
from typing import Annotated, Literal

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

from app.agents.observed_findings import mentions_company
from app.models.evidence import DailyBar, FinancialObservation, Source
from app.persistence.jobs import JobError
from app.tools.calculator import discounted_cash_flow
from app.tools.financial_data import financial_data
from app.tools.market_data import MARKET_INDICES, exchange_date, historical_prices, market_data, now, resolve_company, symbol
from app.tools.news_search import news_search
from app.tools.sessions import session_for
from app.tools.technical_indicators import bollinger_bands, macd, ema, rsi, sma

router = APIRouter(prefix="/api/v1/market", tags=["market"])
_pool = ThreadPoolExecutor(max_workers=5, thread_name_prefix="market-read")


class ChartPoint(BaseModel):
    day: date
    close: float
    open: float | None = None
    high: float | None = None
    low: float | None = None
    volume: float | None = None
    sma: float | None = None
    ema: float | None = None
    upper: float | None = None
    lower: float | None = None
    rsi: float | None = None
    macd: float | None = None
    signal: float | None = None
    histogram: float | None = None
    drawdown: float
    return_percent: float


class PriceHistory(BaseModel):
    ticker: str
    currency: str
    source: Source
    evidence_id: str | None = None
    points: list[ChartPoint]


def chart_history(ticker: str, currency: str, source: Source, bars: list[DailyBar],
                  evidence_id: str | None = None) -> PriceHistory:
    closes, points = [], []
    peak = 0.0
    for bar in bars:
        close = float(bar.close)
        closes.append(close)
        peak = max(close, peak)
        _, upper, lower = bollinger_bands(closes)
        line, signal, histogram = macd(closes)
        o, h, low = (float(v) if v is not None else None for v in (bar.open, bar.high, bar.low))
        valid_ohlc = o is not None and h is not None and low is not None and 0 < low <= min(o, close) <= max(o, close) <= h
        points.append(ChartPoint(
            day=bar.date, close=close, open=o if valid_ohlc else None,
            high=h if valid_ohlc else None, low=low if valid_ohlc else None,
            volume=float(bar.volume) if bar.volume is not None else None, sma=sma(closes, 20), ema=ema(closes, 20),
            upper=upper, lower=lower, rsi=rsi(closes), macd=line, signal=signal, histogram=histogram,
            drawdown=(close / peak - 1) * 100,
            return_percent=(close / closes[0] - 1) * 100,
        ))
    return PriceHistory(ticker=ticker, currency=currency, source=source, evidence_id=evidence_id, points=points)


class MarketQuote(BaseModel):
    ticker: str
    company: str | None = None
    price: float | None = None
    currency: str | None = None
    exchange: str | None = None
    exchange_timezone: str | None = None
    market_state: str | None = None
    sector: str | None = None
    industry: str | None = None
    market_cap: float | None = None
    multiples: dict[str, float] = Field(default_factory=dict)
    change_percent: float | None = None
    as_of: datetime | None = None
    timing: str = "unavailable"
    delay_minutes: float | None = None
    source: Source | None = None
    sparkline: list[float] = Field(default_factory=list)


def _ticker(value: str) -> str:
    try:
        return symbol(value)
    except ValueError:
        raise JobError(422, "invalid_ticker", "Enter a valid ticker.") from None


@lru_cache(maxsize=100)
def _history(ticker: str, bucket: int) -> PriceHistory | None:
    today = now().date()
    result = historical_prices(ticker, today - timedelta(days=365), today + timedelta(days=1))
    if not result.data or not result.data[0].get("currency") or not result.evidence[0].price_bars:
        return None
    record = result.evidence[0]
    return chart_history(ticker, result.data[0]["currency"], record.source, record.price_bars)


def _prior_session(points: list[ChartPoint], day: date, venue: str | None) -> float | None:
    """Never label a multi-session move as the change since the prior close."""
    previous = next((p for p in reversed(points) if p.day < day), None)
    if previous is None or (day - previous.day).days > 7:
        return None
    for distance in range(1, (day - previous.day).days):
        if session_for(venue, day - timedelta(days=distance)).status != "closed":
            return None
    return previous.close


@lru_cache(maxsize=100)
def _quote(ticker: str, bucket: int) -> MarketQuote:
    result = market_data(ticker)
    row = next(((data, record) for data, record in zip(result.data, result.evidence)
                if data.get("price") is not None and data.get("currency") and data.get("as_of")), None)
    profile = next((data for data in result.data if data.get("company")), {})
    metadata = {k: profile[k] for k in ("company", "exchange", "sector", "industry", "market_state", "exchange_timezone") if profile.get(k)}
    history = _history(ticker, bucket // 5)
    sparkline = [p.close for p in history.points[-22:]] if history else []
    if row:
        data, record = row
        day = exchange_date(data["as_of"], data.get("exchange_timezone"))
        baseline = result.previous_close if record.source.name == "Yahoo Finance" else None
        if baseline is None and history and history.currency == data["currency"]:
            baseline = _prior_session(history.points, day, data.get("exchange") or profile.get("exchange"))
        fields = {k: v for k, v in data.items() if k in MarketQuote.model_fields and v is not None}
        return MarketQuote(**(metadata | fields), source=record.source,
            multiples={obs.metric: float(obs.value) for obs in record.observations if obs.unit == "x"},
            change_percent=(data["price"] / baseline - 1) * 100 if baseline else None, sparkline=sparkline)
    if history and history.points:
        last = history.points[-1]
        baseline = _prior_session(history.points, last.day, profile.get("exchange"))
        return MarketQuote(ticker=ticker, price=last.close, currency=history.currency, **metadata,
                           timing="historical", source=history.source, sparkline=sparkline,
                           as_of=datetime.fromisoformat(str(last.day) + "T00:00:00+00:00"),
                           change_percent=(last.close / baseline - 1) * 100 if baseline else None)
    return MarketQuote(ticker=ticker, **metadata)


@router.get("/overview")
def overview(tickers: Annotated[str, Query(max_length=180)] = "^GSPC,^IXIC,AAPL,MSFT,NVDA") -> list[MarketQuote]:
    symbols = list(dict.fromkeys(_ticker(v) for v in tickers.split(",") if v.strip()))
    if not 1 <= len(symbols) <= 8:
        raise JobError(422, "invalid_watchlist", "Request one to eight tickers.")
    bucket = int(monotonic() // 60)
    return list(_pool.map(lambda ticker: _quote(ticker, bucket), symbols))


@router.get("/history/{ticker}")
def history(ticker: str) -> PriceHistory | None:
    return _history(_ticker(ticker), int(monotonic() // 300))


class MarketStatement(BaseModel):
    source: Source
    observations: list[FinancialObservation]


@lru_cache(maxsize=60)
def _statements(ticker: str, bucket: int) -> list[MarketStatement]:
    if ticker in MARKET_INDICES:
        return []
    return [MarketStatement(source=row.source, observations=row.observations)
            for row in financial_data(ticker, "annual").evidence if row.observations][:5]


@router.get("/financials/{ticker}")
def statements(ticker: str) -> list[MarketStatement]:
    return _statements(_ticker(ticker), int(monotonic() // 900))


class SearchMatch(BaseModel):
    ticker: str
    company: str | None = None
    exchange: str | None = None


@lru_cache(maxsize=100)
def _search(query: str, bucket: int) -> list[SearchMatch]:
    return [SearchMatch.model_validate(row) for row in resolve_company(query, max_results=10).data
            if row.get("ticker") and (not row["ticker"].startswith("^") or row["ticker"] in MARKET_INDICES)]


@router.get("/search")
def search(q: Annotated[str, Query(min_length=1, max_length=100)], market: Literal["global", "india", "us"] = "global") -> list[SearchMatch]:
    rows = _search(q.strip(), int(monotonic() // 300)) if q.strip() else []
    def region(row: SearchMatch) -> str | None:
        exchange = (row.exchange or "").upper()
        if row.ticker.endswith((".NS", ".BO")) or row.ticker in {"^NSEI", "^BSESN", "^NSEBANK"}:
            return "india"
        if row.ticker in {"^GSPC", "^IXIC", "^DJI"} or any(tag in exchange for tag in ("NASDAQ", "NYSE", "NMS", "NGM", "NCM", "BATS")):
            return "us"
        return None
    return [row for row in rows if market == "global" or region(row) == market][:8]


class Article(BaseModel):
    headline: str
    source: Source
    direct: bool


@lru_cache(maxsize=70)
def _news(ticker: str, company: str, bucket: int) -> list[Article]:
    today = now().date()
    result = news_search(ticker, today - timedelta(days=14), today)
    return sorted([
        Article(headline=record.observation, source=record.source,
                direct=mentions_company(record.observation, company, ticker))
        for record in result.evidence if record.source.published_at and record.source.url
    ], key=lambda article: (article.direct, article.source.published_at), reverse=True)[:8]


@router.get("/news/{ticker}")
def news(ticker: str, company: Annotated[str, Query(max_length=120)] = "") -> list[Article]:
    return _news(_ticker(ticker), company, int(monotonic() // 300))


class ValuationInputs(BaseModel):
    cash_flows: list[float] = Field(min_length=1, max_length=25)
    discount: float = Field(gt=0, le=1, allow_inf_nan=False)
    growth: float = Field(gt=-1, le=0.5, allow_inf_nan=False)
    unit: Annotated[str, Field(pattern=r"^[A-Z]{3}$")]
    basis: Literal["fcff", "fcfe"]


class ValuationGrid(BaseModel):
    value: float
    rates: list[float]
    growth_rates: list[float]
    cells: list[list[float | None]]


@router.post("/valuation")
def calculate_valuation(body: ValuationInputs) -> ValuationGrid:
    try:
        estimate = discounted_cash_flow(body.cash_flows, body.discount, body.growth)
    except (ArithmeticError, ValueError):
        raise JobError(422, "invalid_valuation", "Use finite cash flows with positive terminal cash flow and a discount rate above terminal growth.") from None
    rates = [round(body.discount + shift, 5) for shift in (-0.02, -0.01, 0, 0.01, 0.02)]
    growths = [round(body.growth + shift, 5) for shift in (-0.01, -0.005, 0, 0.005, 0.01)]
    cells = []
    for rate in rates:
        row = []
        for growth in growths:
            try:
                row.append(discounted_cash_flow(body.cash_flows, rate, growth) if rate > 0 else None)
            except (ArithmeticError, ValueError):
                row.append(None)
        cells.append(row)
    return ValuationGrid(value=estimate, rates=rates, growth_rates=growths, cells=cells)
