"""Daily indicators on uninterrupted trailing observations.

Every indicator uses only the newest uninterrupted run of valid values. A missing
or non-finite value ends that run, and an indicator without enough valid history
returns None (or a tuple of Nones) instead of guessing.
"""

from datetime import date
from itertools import pairwise
from math import isfinite, log, sqrt
from statistics import mean, pstdev, stdev

from app.models.evidence import FinancialObservation
from app.tools.market_data import Result, historical_prices, number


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


def volatility(values, window=20):
    """Annualized sample standard deviation of daily log returns, 252 sessions."""
    if window < 2:
        raise ValueError("At least two returns required")
    series = trailing(values[-window - 1 :])
    if len(series) <= window or min(series) <= 0:
        return None
    return stdev(log(b / a) for a, b in pairwise(series)) * sqrt(252)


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
    result = historical_prices(ticker, start, end)
    if not result.data:
        return result
    row = result.data[0]
    bars = row.pop("bars")
    closes = [bar["close"] for bar in bars]
    highs = [bar["high"] for bar in bars]
    lows = [bar["low"] for bar in bars]
    volumes = [bar["volume"] for bar in bars]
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
        max_drawdown=max_drawdown(closes),
    )
    for key, value in metrics.items():
        if value is None:
            result.missing(key, "Insufficient valid history or undefined calculation")
    result.evidence[0].observation = f"{row['ticker']} daily technical indicators"
    result.evidence[0].price_bars = []
    result.evidence[0].observations = [
        FinancialObservation(
            metric=label, value=metrics[key], unit=unit, period=result.evidence[0].period,
            method=f"{label} calculated from daily unadjusted OHLCV",
        )
        for label, key, unit in (
            ("20-session SMA", "sma20", row["currency"]),
            ("20-session EMA", "ema20", row["currency"]),
            ("14-session RSI", "rsi14", "0–100"),
            ("MACD histogram", "histogram", row["currency"]),
            ("Recent versus prior 20-session average volume", "volume_change", "fraction"),
            ("20-session low", "support", row["currency"]),
            ("20-session high", "resistance", row["currency"]),
            ("Annualized volatility", "annual_volatility", "fraction"),
            ("Maximum drawdown", "max_drawdown", "fraction"),
        )
        if metrics[key] is not None and unit
    ]
    row.update(
        metrics=metrics,
        units={
            "price_indicators": row["currency"],
            "rsi14": "0-100",
            "annual_volatility": "fraction",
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
            "Unadjusted daily bars, 252 sessions per year, MACD 12/26/9",
            "Volume change compares consecutive 20-session means. Levels use 20-session extrema.",
            "Bollinger 20 sessions, 2 population standard deviations. ATR 14 and "
            "stochastic 14/3 use the stated smoothing. Price-level fields "
            "(bands, ATR) are in the price currency.",
            "OBV starts at 0 on the first bar of the requested range. Drawdowns "
            "are measured from the running peak inside the requested range.",
        ]
    )
    return result
