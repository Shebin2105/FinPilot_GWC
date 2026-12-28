"""Daily indicators on uninterrupted trailing observations.

Every indicator uses only the newest uninterrupted run of valid values. A missing
or non-finite value ends that run, and an indicator without enough valid history
returns None (or a tuple of Nones) instead of guessing.
"""

from datetime import date, timedelta
from decimal import Decimal
from itertools import pairwise
from math import isfinite, log, sqrt
from statistics import covariance, mean, pstdev, stdev, variance

from app.models.evidence import DailyBar, Evidence, FinancialObservation, FinancialPeriod, Source
from app.tools.market_data import Result, historical_prices, now, number, symbol
from app.tools.sessions import session_for


def trailing(values):
    valid = []
    for value in reversed(values):
        if number(value) is None:
            break
        valid.append(float(value))
    return valid[::-1]


def aligned(*series):
    """Newest run of rows where every series is valid, as one list per series."""
    if len({len(values) for values in series}) > 1:
        raise ValueError("Series must have equal length")
    rows = []
    for row in zip(*(reversed(values) for values in series)):
        if any(number(value) is None for value in row):
            break
        rows.append(tuple(float(value) for value in row))
    rows.reverse()
    if not rows:
        return tuple([] for _ in series)
    return tuple(list(column) for column in zip(*rows))


def sma(values, window):
    if window < 1:
        raise ValueError("Positive window required")
    series = trailing(values[-window:])
    return mean(series) if len(series) == window else None


def ema_series(values, window):
    if window < 1:
        raise ValueError("Positive window required")
    series = trailing(values)
    if len(series) < window:
        return []
    output = [mean(series[:window])]
    for value in series[window:]:
        output.append(output[-1] + 2 * (value - output[-1]) / (window + 1))
    return output


def ema(values, window):
    series = ema_series(values, window)
    return series[-1] if series else None


def rsi(values, window=14):
    """Wilder smoothing with a neutral reading for flat prices."""
    if window < 1:
        raise ValueError("Positive window required")
    series = trailing(values)
    if len(series) <= window:
        return None
    changes = [b - a for a, b in pairwise(series)]
    gain = mean(max(x, 0) for x in changes[:window])
    loss = mean(max(-x, 0) for x in changes[:window])
    for change in changes[window:]:
        gain += (max(change, 0) - gain) / window
        loss += (max(-change, 0) - loss) / window
    return 100 * gain / (gain + loss) if gain + loss else 50


def macd(values):
    fast, slow = ema_series(values, 12), ema_series(values, 26)
    if not slow:
        return None, None, None
    line = [a - b for a, b in zip(fast[-len(slow) :], slow)]
    signal = ema(line, 9)
    return line[-1], signal, line[-1] - signal if signal is not None else None


def _log_returns(values, window):
    if window < 2:
        raise ValueError("At least two returns required")
    series = trailing(values[-window - 1 :])
    if len(series) <= window or min(series) <= 0:
        return []
    return [log(b) - log(a) for a, b in pairwise(series)]


def volatility(values, window=20):
    """Annualized sample standard deviation of daily log returns, 252 sessions."""
    returns = _log_returns(values, window)
    return stdev(returns) * sqrt(252) if returns else None


def downside_deviation(values, window=20):
    """Annualized RMS shortfall from zero, dividing by all returns in the window."""
    returns = _log_returns(values, window)
    if not returns:
        return None
    return sqrt(252 * mean(min(r, 0.0) ** 2 for r in returns))


def bollinger_bands(values, window=20, num_std=2.0):
    """Return (middle, upper, lower) price levels.

    middle = SMA(window); upper/lower = middle +/- num_std * population standard
    deviation of the same window closes. Needs `window` consecutive valid prices
    (window >= 2) and a finite num_std >= 0. Unit: price currency.
    """
    if window < 2:
        raise ValueError("At least two observations required")
    if not isfinite(num_std) or num_std < 0:
        raise ValueError("Nonnegative finite band width required")
    series = trailing(values[-window:])
    if len(series) != window:
        return None, None, None
    middle = mean(series)
    width = num_std * pstdev(series)
    return middle, middle + width, middle - width


def atr(highs, lows, closes, window=14):
    """Average true range with Wilder smoothing. Unit: price currency.

    TR = max(high - low, |high - previous close|, |low - previous close|).
    The first ATR is the mean of the first `window` TRs, then
    ATR = ATR + (TR - ATR) / window. Needs window + 1 consecutive valid bars
    (the first bar only supplies a previous close) and high >= low on every bar.
    """
    if window < 1:
        raise ValueError("Positive window required")
    high, low, close = aligned(highs, lows, closes)
    if len(close) <= window or any(h < l for h, l in zip(high, low)):
        return None
    ranges = [
        max(h - l, abs(h - c), abs(l - c))
        for h, l, c in zip(high[1:], low[1:], close)
    ]
    value = mean(ranges[:window])
    for true_range in ranges[window:]:
        value += (true_range - value) / window
    return value


def stochastic(highs, lows, closes, window=14, smooth=3):
    """Return (%K, %D) on a 0-100 scale.

    %K = 100 * (close - lowest low) / (highest high - lowest low) over `window`
    bars, with a neutral 50 when the range is flat. %D = mean of the last `smooth`
    %K values. Needs `window` consecutive valid bars for %K and
    window + smooth - 1 for %D (%D is None until then). Every close must lie
    within its own bar's low-high range.
    """
    if window < 1 or smooth < 1:
        raise ValueError("Positive window required")
    high, low, close = aligned(highs, lows, closes)
    if len(close) < window or any(
        not l <= c <= h for h, l, c in zip(high, low, close)
    ):
        return None, None

    def percent_k(end):
        top, bottom = max(high[end - window : end]), min(low[end - window : end])
        return 100 * (close[end - 1] - bottom) / (top - bottom) if top > bottom else 50

    start = max(window, len(close) - smooth + 1)
    values = [percent_k(end) for end in range(start, len(close) + 1)]
    return values[-1], (mean(values) if len(values) == smooth else None)


def obv(closes, volumes):
    """On-balance volume. Unit: shares (same unit as volume).

    Starts at 0 on the first valid bar of the supplied run, then adds that bar's
    volume when the close rose, subtracts it when the close fell and adds nothing
    when unchanged. The level depends on the start of the run, so compare changes
    rather than absolute values across different windows. Volume must be >= 0.
    """
    close, volume = aligned(closes, volumes)
    if len(close) < 2 or min(volume) < 0:
        return None
    total = 0.0
    for (previous, current), traded in zip(pairwise(close), volume[1:]):
        total += traded if current > previous else -traded if current < previous else 0
    return total


def drawdown_series(values):
    """Fractional decline from the running peak: price / peak - 1 (0 or negative).

    Needs an uninterrupted run of positive prices; otherwise returns [].
    """
    series = trailing(values)
    if not series or min(series) <= 0:
        return []
    peak, output = series[0], []
    for value in series:
        peak = max(peak, value)
        output.append(value / peak - 1)
    return output


def current_drawdown(values):
    """Latest price versus the running peak of the run, as a fraction <= 0."""
    series = drawdown_series(values)
    return series[-1] if series else None


def max_drawdown(values):
    """Largest peak-to-trough decline of the run, as a fraction <= 0."""
    series = drawdown_series(values)
    return min(series) if series else None


def technical_indicators(ticker: str, start: date, end: date) -> Result:
    """Compute daily indicators through the last session before end (exclusive)."""
    return indicators_from_history(historical_prices(ticker, start, end), ticker, start, end)


def _history(result: Result, start: date, end: date) -> tuple[dict, Evidence, list[DailyBar]]:
    if len(result.data) != 1 or len(result.evidence) != 1:
        raise ValueError("One dated price series is required per listing")
    row, evidence = result.data[0], result.evidence[0]
    if (row.get("evidence_id") != evidence.evidence_id
            or evidence.source.listing not in (None, row.get("ticker"))):
        raise ValueError("Price listing and source identifiers do not agree")
    raw = row.get("bars")
    if not isinstance(raw, list) or not raw:
        raise ValueError("No price observations in the requested window")
    try:
        bars = [DailyBar.model_validate(b) for b in raw[-400:]]
    except ValueError:
        raise ValueError("A price bar contains invalid fields or a nonpositive close") from None
    today = now().date()
    if (any(not start <= b.date < end or b.date > today or number(b.close) is None for b in bars)
            or any(a.date >= b.date for a, b in pairwise(bars))):
        raise ValueError("Session dates must be distinct, ascending and inside the requested period")
    if row.get("adjustment") != "unadjusted":
        raise ValueError("The history must identify its price basis as unadjusted")
    if evidence.period is None or evidence.period.end != bars[-1].date or (
        evidence.period.start and evidence.period.start > bars[0].date
    ):
        raise ValueError("Session dates do not match the evidence period")
    if evidence.price_bars and evidence.price_bars != bars:
        raise ValueError("Price inputs differ from the saved evidence")
    return row, evidence, bars


def verified_sma20(bars: list[DailyBar], exchange: str | None, end: date,
                   reported: Decimal | None = None) -> Decimal | None:
    """Recompute the trailing mean from twenty distinct, consecutive exchange closes.

    This is also used on historical reports. Calendar checks are relative to the
    saved period, and the upstream price adapter confirms session completion.
    """
    recent = bars[-20:]
    if len(recent) != 20 or recent[-1].date != end or (end - recent[0].date).days > 60:
        return None
    if any(left.date >= right.date for left, right in pairwise(recent)):
        return None
    dates = {bar.date for bar in recent}
    for offset in range((end - recent[0].date).days + 1):
        day = recent[0].date + timedelta(days=offset)
        status = session_for(exchange, day).status
        if status == "unconfirmed" or (status == "open") != (day in dates):
            return None
    average = sum(b.close for b in recent) / 20
    # Indicator tools may have serialized a float. Do not accept material differences.
    if average <= 0 or reported is not None and abs(reported - average) > average * Decimal("1e-8"):
        return None
    return average


def _complete_sessions(bars: list[DailyBar], currency: str) -> bool:
    """Verify the supported domestic daily series, including gaps shared by two feeds."""
    if currency not in ("USD", "INR"):
        return False
    calendar = "NSE" if currency == "INR" else "NYSE"
    dates = {b.date for b in bars}
    window = (bars[-1].date - bars[0].date).days
    if window > 610:  # _history accepts up to 400 completed daily observations
        return False
    current = now()
    for offset in range(window + 1):
        day = bars[0].date + timedelta(days=offset)
        session = session_for(calendar, day)
        if (session.status == "unconfirmed" or (session.status == "open") != (day in dates)
                or (session.closes and session.closes > current)):
            return False
    return True


def _relative_observations(ticker, index, bars, index_bars, currency):
    """Use identical sessions over the entire price window, never a sparse intersection."""
    if (len(bars) != len(index_bars) or any(a.date != b.date for a, b in zip(bars, index_bars))
            or not _complete_sessions(bars, currency)):
        return []
    period = FinancialPeriod(start=bars[0].date, end=bars[-1].date, label="daily")
    series = {name: [b.close for b in rows] for name, rows in ((ticker, bars), (index, index_bars))}
    output = []
    for label, method, calculate in (
        ("Relative price return", "closing price change as a fraction of the starting price",
         lambda values: values[-1] / values[0] - 1),
        ("Relative annualized volatility", "annualized sample volatility of daily log returns (252 sessions)",
         lambda values: volatility(values, len(values) - 1)),
        ("Relative maximum drawdown", "signed maximum drawdown from a running peak", max_drawdown),
    ):
        values = {name: calculate(prices) for name, prices in series.items()}
        output.append(FinancialObservation(
            metric=label, value=values[ticker] - values[index], unit="fraction", period=period,
            operands=values, method=f"{ticker} minus {index} for {method}, using unadjusted prices.",
        ))
    return output


def _add_beta(result: Result, benchmark: Result, bars: list[DailyBar], start: date, end: date,
              *, compare: bool = False) -> None:
    """Estimate trailing market beta over 20 to 60 synchronous daily log returns."""
    stock = result.data[0]
    market, reference, index_bars = _history(benchmark, start, end)
    index = market.get("ticker")
    ticker = stock["ticker"]
    if not isinstance(index, str) or symbol(index) != index or index == ticker:
        raise ValueError("A distinct, valid benchmark symbol is required")
    currency = stock.get("currency")
    if currency not in ("USD", "INR") or market.get("currency") != currency:
        raise ValueError("The benchmark and security require the same verified currency")
    if any(row.get("session_status") != "confirmed" for row in (stock, market)):
        raise ValueError("Both histories require confirmed unadjusted sessions")
    count = min(61, len(bars), len(index_bars))
    if count < 21:
        raise ValueError("Beta requires at least 21 closing prices for 20 paired returns")
    # Both series must end on the same day. Stop at the first mismatch or
    # exchange-calendar gap, without splicing across missing trading days.
    matched = 0
    for asset, comparison in zip(reversed(bars[-count:]), reversed(index_bars[-count:])):
        if asset.date != comparison.date:
            break
        matched += 1
    if matched < 21:
        raise ValueError("Benchmark session dates do not align with the security")
    # Completeness of a trailing window is monotone as it grows. Find the
    # longest valid window in at most six checks after the 21-close minimum.
    if not _complete_sessions(bars[-21:], currency):
        raise ValueError("Daily beta requires consecutive, completed exchange sessions")
    count, upper = 21, matched
    while count < upper:
        candidate = (count + upper + 1) // 2
        if _complete_sessions(bars[-candidate:], currency):
            count = candidate
        else:
            upper = candidate - 1
    share, index_series = bars[-count:], index_bars[-count:]
    asset_returns = _log_returns([b.close for b in share], count - 1)
    index_returns = _log_returns([b.close for b in index_series], count - 1)
    if not asset_returns or not index_returns:
        raise ValueError("Beta requires finite positive prices for both series")
    market_variance = variance(index_returns)
    if market_variance < 1e-24:
        raise ValueError("Benchmark return variance is zero or numerically negligible")
    beta = covariance(asset_returns, index_returns) / market_variance
    security = result.evidence[0]
    if not reference.source.url or not security.source.url:
        raise ValueError("Beta requires links to both price sources")
    period = FinancialPeriod(start=share[0].date, end=share[-1].date, label="daily")
    source = Source(
        name="FinPilot price analysis", url=security.source.url, listing=ticker,
        reference=f"{ticker} and {index} unadjusted closes in {currency}",
        related_urls={f"{index} benchmark history": reference.source.url},
        retrieved_at=max(security.source.retrieved_at, reference.source.retrieved_at),
    )
    # Keep both inputs directly in the calculation record. A benchmark must never
    # become a candidate for the security's chart or satisfy its price checklist.
    point = FinancialObservation(
        metric="Beta", value=beta, unit="x", period=period,
        method=(f"Covariance of {count-1} daily log returns with {index} divided by "
                f"{index} return variance. Both price series are unadjusted in {currency}."),
        operands={f"{name} close {bar.date}": bar.close
                  for name, series in ((ticker, share), (index, index_series)) for bar in series},
    )
    record = Evidence(
        evidence_id=f"beta:{security.evidence_id}:{reference.evidence_id}",
        observation=f"{ticker} daily beta relative to {index}", source=source,
        period=period, observations=[point],
        assumptions=[f"{name} prices from {s.name} retrieved {s.retrieved_at.isoformat()}"
                     for name, s in ((ticker, security.source), (index, reference.source))],
    )
    if compare:
        relatives = _relative_observations(ticker, index, bars, index_bars, currency)
        if relatives:
            record.observations.extend(relatives)
            record.period = relatives[0].period
            record.observation = f"{ticker} daily beta and relative performance against {index}"
        else:
            result.missing("Relative performance", "The two listings lack matching sessions across the full window")
    result.evidence.append(record)
    result.data.append({"ticker": ticker, "benchmark": index, "evidence_id": record.evidence_id,
                        "metrics": {"beta": beta}, "units": {"beta": "x"},
                        "start": period.start, "end": period.end, "paired_returns": count - 1})
    if compare and relatives:
        result.data[-1]["relative_performance"] = {
            "start": record.period.start, "end": record.period.end,
            "differences_in_fractions": {p.metric: p.value for p in relatives},
        }


def historical_tail(closes):
    """Signed loss, positive for losses. 100 simple returns give exactly five tail observations."""
    if len(closes) < 101 or any(p is None or p <= 0 for p in closes[-101:]):
        return None
    losses = sorted((1 - end / start for start, end in pairwise(closes[-101:])), reverse=True)
    return losses[5], sum(losses[:5]) / 5  # nearest-rank 95th percentile, mean above


def indicators_from_history(
    result: Result, ticker: str, start: date, end: date, *, benchmark: Result | None = None,
    compare: bool = False,
) -> Result:
    """Derive indicators from a validated price response without changing cached history."""
    result = result.model_copy(deep=True)
    if not result.data:
        if benchmark is not None:
            result.missing("Beta", "The security has no usable price history")
        return result
    try:
        row, record, series = _history(result, start, end)
        if row.get("ticker") != symbol(ticker):
            raise ValueError("Security history does not match the requested ticker")
    except ValueError as exc:
        result.data.clear()
        result.evidence.clear()
        result.missing("technical indicators", str(exc))
        if benchmark is not None:
            result.missing("Beta", str(exc))
        return result
    row.pop("bars")
    row.setdefault("currency", None)
    row["evidence_id"] = record.evidence_id = f"indicators:{record.evidence_id}"
    record.price_bars = series
    record.period = FinancialPeriod(start=series[0].date, end=series[-1].date)
    bars = [b.model_dump() for b in series]
    closes = [bar["close"] for bar in bars]
    highs = [bar["high"] for bar in bars]
    lows = [bar["low"] for bar in bars]
    volumes = [v if v is not None and v >= 0 else None for v in (bar["volume"] for bar in bars)]
    previous = sma(volumes[:-20], 20)
    current = sma(volumes, 20)
    line, signal, histogram = macd(closes)
    metrics = {
        "sma20": sma(closes, 20),
        "ema20": ema(closes, 20),
        "rsi14": rsi(closes),
        "macd": line,
        "signal": signal,
        "histogram": histogram,
        "annual_volatility": volatility(closes),
        "annual_downside": downside_deviation(closes),
        "volume_change": current / previous - 1
        if previous and current is not None
        else None,
    }
    # Trailing 20-session lowest low and highest high, including the latest bar.
    for key, field, operation in (("support", "low", min), ("resistance", "high", max)):
        values = trailing([bar[field] for bar in bars[-20:]])
        metrics[key] = operation(values) if len(values) == 20 else None
    middle, upper, lower = bollinger_bands(closes)
    stochastic_k, stochastic_d = stochastic(highs, lows, closes)
    metrics.update(
        bollinger_middle=middle,
        bollinger_upper=upper,
        bollinger_lower=lower,
        bollinger_bandwidth=(upper - lower) / middle
        if middle is not None and middle > 0
        else None,
        atr14=atr(highs, lows, closes),
        stochastic_k=stochastic_k,
        stochastic_d=stochastic_d,
        obv=obv(closes, volumes),
        current_drawdown=current_drawdown(closes),
        max_drawdown=max_drawdown(closes) if len(closes) >= 2 else None,
    )
    complete_risk_window = (row.get("session_status") == "confirmed" and len(series) >= 21
                            and _complete_sessions(series[-21:], row["currency"]))
    if complete_risk_window and len(series) >= 101 and _complete_sessions(series[-101:], row["currency"]):
        tail = historical_tail(closes)
        if tail:
            metrics["var95"], metrics["es95"] = tail
    for key, value in metrics.items():
        if key in {"annual_downside", "annual_volatility"} and not complete_risk_window:
            metrics[key] = None
            result.missing(key, "Annualization requires 21 consecutive confirmed closes")
            continue
        if value is None:
            result.missing(key, "Insufficient valid history or undefined calculation")
    result.evidence[0].observation = f"{row['ticker']} daily technical indicators"
    # The price history may span a year, but 20 log returns use exactly 21 closes.
    windows = {
        "sma20": 20, "support": 20, "resistance": 20, "volume_change": 40,
        "var95": 101, "es95": 101, "annual_volatility": 21, "annual_downside": 21,
        "atr14": len(aligned(highs, lows, closes)[-1]),
    }
    methods = {
        "var95": "95th percentile (nearest rank) of 100 daily simple losses, unadjusted closes. Positive means loss.",
        "es95": "Mean of the five largest daily simple losses in 100 returns, unadjusted closes. Positive means loss.",
        "annual_volatility": "Sample standard deviation of 20 daily log returns × √252",
        "annual_downside": "Root mean square of negative log returns over all 20 sessions, zero target, × √252",
        "max_drawdown": "Minimum close divided by its running peak minus one within the sample",
        "rsi14": "Wilder smoothing of gains and losses over 14 changes, flat series = 50",
        "ema20": "20-session EMA seeded with the first 20-session simple average",
        "macd": "12-session EMA minus 26-session EMA",
        "signal": "9-session EMA of the MACD line",
        "histogram": "MACD line minus signal line",
        "atr14": "Wilder average of the true range over 14 sessions, including overnight gaps",
        "volume_change": "Latest 20-session mean volume divided by the prior 20-session mean minus one",
    }
    result.evidence[0].observations = [
        FinancialObservation(
            metric=label, value=metrics[key], unit=unit,
            period=FinancialPeriod(start=bars[-windows.get(key, len(bars))]["date"], end=bars[-1]["date"], label="daily"),
            method=methods.get(key, f"{label} calculated from daily unadjusted OHLCV"),
        )
        for label, key, unit in (
            ("20-session SMA", "sma20", row["currency"]),
            ("20-session EMA", "ema20", row["currency"]),
            ("14-session RSI", "rsi14", "0–100"),
            ("MACD line", "macd", row["currency"]),
            ("MACD signal", "signal", row["currency"]),
            ("MACD histogram", "histogram", row["currency"]),
            ("14-session ATR", "atr14", row["currency"]),
            ("Recent versus prior 20-session average volume", "volume_change", "fraction"),
            ("20-session low", "support", row["currency"]),
            ("20-session high", "resistance", row["currency"]),
            ("Annualized volatility", "annual_volatility", "fraction"),
            ("Annualized downside deviation", "annual_downside", "fraction"),
            ("Maximum drawdown", "max_drawdown", "fraction"),
            ("Historical VaR (1 day, 95%)", "var95", "fraction"),
            ("Expected shortfall (1 day, 95%)", "es95", "fraction"),
        )
        if metrics.get(key) is not None and unit
    ]
    row.update(
        metrics=metrics,
        units={
            "price_indicators": row["currency"],
            "rsi14": "0-100",
            "annual_volatility": "fraction",
            "annual_downside": "fraction", "var95": "fraction", "es95": "fraction",
            "volume_change": "fraction",
            "bollinger_bandwidth": "fraction",
            "stochastic_k": "0-100",
            "stochastic_d": "0-100",
            "obv": "shares",
            "current_drawdown": "fraction",
            "max_drawdown": "fraction",
        },
    )
    result.evidence[0].assumptions.extend(
        [
            f"Last {len(bars)} available unadjusted daily bars, 252 sessions per year, MACD 12/26/9",
            "Volatility and downside deviation use the latest 20 daily log returns. Downside target is zero.",
            "Volume change compares consecutive 20-session means. Levels use 20-session extrema.",
            "Bollinger 20 sessions, 2 population standard deviations. ATR 14 and "
            "stochastic 14/3 use the stated smoothing. Price-level fields "
            "(bands, ATR) are in the price currency.",
            "OBV starts at 0 on the first bar of the requested range. Drawdowns "
            "are measured from the running peak inside the requested range.",
        ]
    )
    if benchmark is not None:
        try:
            _add_beta(result, benchmark, series, start, end, compare=compare)
        except ValueError as exc:
            result.missing("Beta", str(exc))
    return result
