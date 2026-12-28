"""Recognize explicit market research without treating every mention of price as a chart request."""
from dataclasses import dataclass
import re

# Keep the query separate from default task descriptions, which list all five roles.
_TARGET = re.compile(
    r"\b(?:(?:share )?price targets?|target (?:share )?prices?|fair prices?|intrinsic prices?|"
    r"price\s*(?:/|\bto\b)\s*(?:earnings|book(?: value)?|sales|(?:free )?cash flow))\b"
)
_OPERATING = re.compile(
    r"\b(?:earnings|sales|revenue|operating|business|profit|margin|demand|production|shipment|delivery|"
    r"deliveries|product|orders?|manufacturing|transaction|unit|export|import|loan|deposit|business segment)"
    r"\s+(?:volumes?|momentum|trends?)\b"
)
_TREND = (
    r"(?:market|price|stock|share|trading|equity|chart|stock price|share price)"
    r"\s+(?:trends?|direction|performance|action|movements?|moves?|momentum|patterns?|returns?|trajectory)"
    r"|trends? in (?:the )?(?:market|stock|(?:share )?price)s?|moving averages?|sma|ema|uptrend|downtrend"
)
_TECH = (
    rf"{_TREND}|price history|historical prices?|technicals?|technical analysis|beta|prices?|"
    r"volumes?|rsi|macd|momentum|relative strength|support and resistance|trading patterns?"
)
_EXCLUDE = re.compile(
    rf"\b(?:no|without|excluding|exclude|except|skip|omit|ignore|do not (?:include|analy[sz]e|review))"
    rf"\s+(?:any |the )?(?:{_TECH})\b"
)
_COMPARE = re.compile(
    r"\b(?:relative (?:strength|performance|returns?)|benchmark performance|"
    r"(?:against|vs|versus|relative to|compared (?:to|with)) (?:the )?(?:nifty|s&p|index|benchmark))\b"
)


@dataclass(frozen=True)
class TechnicalScope:
    text: str
    requested: bool
    excluded: bool
    trend: bool
    comparison: bool


def technical_scope(query: str) -> TechnicalScope:
    text = re.sub(r"[\s‐‑–—-]+", " ", query.casefold())
    text = _TARGET.sub("valuation", text)
    text = _OPERATING.sub("financial performance", text)
    # Market share is an operating measure. A different clause may still request a price trend.
    text = re.sub(r"\bmarket share(?: trends?)?\b", "financial performance", text)
    positive, exclusions = _EXCLUDE.subn(" ", text)
    comparison = bool(_COMPARE.search(positive))
    trend = bool(re.search(rf"\b(?:{_TREND})\b", positive))
    requested = comparison or bool(re.search(rf"\b(?:{_TECH})\b", positive))
    return TechnicalScope(positive, requested, bool(exclusions and not requested), trend, comparison)

