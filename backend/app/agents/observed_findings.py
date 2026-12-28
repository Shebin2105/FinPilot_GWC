"""Render limited, sourced observations when specialist synthesis fails."""

from decimal import Decimal, InvalidOperation
from math import isfinite
import re
from typing import Any

from app.models.evidence import Evidence
from app.models.schemas import Claim, Specialist

STRUCTURED_SUMMARY_GAP = "structured_summary"


def mentions_company(headline: str, company: str, ticker: str) -> bool:
    company = re.sub(r"[,.]?\s+(?:incorporated|inc|corporation|corp|limited|ltd|plc)\.?$", "",
                     company, flags=re.I).strip()
    names = [re.escape(value) for value in (company, ticker) if value]
    return bool(names and re.search(r"(?<!\w)(?:" + "|".join(names) + r")(?!\w)", headline, re.I))

_STATEMENT_PRIORITIES = {
    "fundamental": (("revenue", "Revenue"), ("net_income", "Net income"), ("debt", "Total debt")),
    "valuation": (("revenue", "Revenue"), ("net_income", "Net income")),
    "risk": (("debt", "Total debt"), ("current_ratio", "Current ratio"), ("debt_to_equity", "Debt-to-equity")),
}
_RATIOS = {"current_ratio", "debt_to_equity"}
_STATEMENT_FIELDS = {
    "revenue": ("income", "Total Revenue"),
    "net_income": ("income", "Net Income"),
    "debt": ("balance", "Total Debt"),
}


def _numeric(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def _statement_observation(row: dict[str, Any], specialist: Specialist) -> str:
    metrics = row.get("metrics") or {}
    values = []
    for key, name in _STATEMENT_PRIORITIES[specialist]:
        value = metrics.get(key)
        if value is None and key in _STATEMENT_FIELDS:
            statement, field = _STATEMENT_FIELDS[key]
            value = (row.get("key_lines") or {}).get(statement, {}).get(field)
        # Filing adapters serialize exact Decimal values as strings.
        if isinstance(value, str):
            try:
                value = Decimal(value)
            except InvalidOperation:
                continue
        if isinstance(value, Decimal) and (not value.is_finite() or abs(value.adjusted()) > 50):
            continue
        if (_numeric(value) or isinstance(value, Decimal)) and (key in _RATIOS or row.get("currency")):
            rendered = f"{value:.2f}x" if key in _RATIOS else f"{value:,.2f} {row['currency']}"
            values.append(f"{name} {rendered}")
    frequency = row.get("frequency")
    if not values or not row.get("end") or frequency not in ("annual", "quarterly"):
        return ""
    return f"{frequency.capitalize()} statement for the period ended {row['end']}: " + "; ".join(values)


def _price_observation(row: dict[str, Any]) -> str:
    last = row.get("last_bar") or (row.get("bars") or [{}])[-1]
    day = last.get("date")
    close = last.get("close")
    if day and _numeric(close) and row.get("currency"):
        return f"Daily closing price on {day}: {close:,.2f} {row['currency']}"
    if row.get("as_of") and _numeric(row.get("price")) and row.get("currency"):
        return f"Provider quote at {row['as_of']}: {row['price']:,.2f} {row['currency']}"
    return ""


def _indicator_observation(row: dict[str, Any], item: Evidence) -> str:
    metrics = row.get("metrics") or {}
    currency = row.get("currency")
    values = []
    for name, key in (("20-session SMA", "sma20"), ("20-session EMA", "ema20"), ("14-session RSI", "rsi14")):
        value = metrics.get(key)
        if _numeric(value) and (key == "rsi14" or currency):
            unit = "" if key == "rsi14" else f" {currency}"
            values.append(f"{name} {value:,.2f}{unit}")
    return f"Technical indicators through {item.period.end}: " + "; ".join(values) if values and item.period else ""


def observed_findings(
    specialist: Specialist, batches: list[dict[str, Any]], evidence: dict[str, Evidence],
    *, company: str = "", ticker: str = "",
) -> list[Claim]:
    """Publish direct observations with real evidence IDs and no model interpretation."""
    preferred_tools = {
        "fundamental": ("financial_data",),
        "valuation": ("market_data", "financial_data"),
        "risk": ("financial_data", "technical_indicators", "historical_prices"),
        "technical": ("technical_indicators", "historical_prices"),
        "news": ("tavily_search", "news_search"),
    }
    claims: list[Claim] = []
    seen: set[str] = set()
    for tool in preferred_tools[specialist]:
        rows = (row for batch in batches if batch["tool"] == tool for row in batch["data"])
        added = 0
        for row in rows:
            item = evidence.get(row.get("evidence_id"))
            if item is None or item.evidence_id in seen:
                continue
            if tool == "financial_data":
                statement = _statement_observation(row, specialist)
            elif tool == "technical_indicators":
                if specialist == "risk":
                    values = [f"{p.metric} {p.value:.2%}" for p in item.observations
                              if p.metric in {"Maximum drawdown", "Annualized volatility",
                                              "Annualized downside deviation"} and p.unit == "fraction"]
                    statement = f"Risk through {item.period.end}: " + ", ".join(values) if values and item.period else ""
                else:
                    statement = _indicator_observation(row, item)
            elif tool in {"news_search", "tavily_search"}:
                headline = row.get("headline")
                published = item.source.published_at
                statement = (
                    f"Published headline ({published.date()}): {headline}"
                    if published and headline and headline != "[filtered-untrusted-text]" else ""
                )
                if company and not mentions_company(headline or "", company, ticker):
                    continue
            else:
                statement = _price_observation(row)
            if statement:
                seen.add(item.evidence_id)
                claims.append(Claim(
                    claim_id=f"{specialist}-observed-{len(claims) + 1}", statement=statement,
                    evidence_ids=[item.evidence_id],
                ))
                added += 1
                if added == (2 if tool in {"financial_data", "news_search", "tavily_search"} else 1):
                    break
    return claims
