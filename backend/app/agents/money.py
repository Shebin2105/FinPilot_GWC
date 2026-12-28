"""Parse user investment amounts exactly and keep monetary text out of issuer searches."""

from decimal import Decimal
import re

_CODES = {
    "₹": "INR", "inr": "INR", "rs": "INR", "rupee": "INR", "rupees": "INR",
    "$": "USD", "usd": "USD", "dollar": "USD", "dollars": "USD",
    "€": "EUR", "eur": "EUR", "£": "GBP", "gbp": "GBP",
}
_SCALES = {"": 1, "k": 1000, "m": 1_000_000, "lakh": 100_000, "crore": 10_000_000}
_CURRENCY = r"(?:₹|\$|€|£|INR|Rs\.?|rupees?|USD|dollars?|EUR|GBP)"
_NUMBER = r"(?:[1-9]\d{0,2}(?:,\d{3})+|[1-9]\d?(?:,\d{2})+,\d{3}|[1-9]\d*|0)(?:\.\d{1,2})?"
_SCALE = r"(?:lakh|crore|[km])"
_AMOUNT = re.compile(
    rf"(?<![\w.,+−-])(?:(?P<prefix>{_CURRENCY})\s*)?"
    rf"(?P<number>{_NUMBER})(?:\s*(?P<scale>{_SCALE}))?"
    rf"(?:\s*(?P<suffix>{_CURRENCY}))?(?!\w|[.,]+\d)", re.I,
)
_PRICE = re.compile(
    r"\b(?:price|quote|target|below|above|at|under|over|per share|trading (?:for|at))"
    r"\s*(?:(?:of|is)\s*)?[:=]?\s*$", re.I,
)
_PRIVATE = re.compile(
    rf"[₹$€£]|\b{_CURRENCY}\s*[+−-]?\s*\d|\d\s*(?:{_SCALE}\s*)?{_CURRENCY}\b", re.I,
)


def contains_money(text: str) -> bool:
    """Fail closed even on invalid amounts in an external search query."""
    return bool(_PRIVATE.search(text))


def _value(match: re.Match) -> str | None:
    prefix, suffix = match["prefix"], match["suffix"]
    if bool(prefix) == bool(suffix):
        return None
    code = _CODES[(prefix or suffix).lower().rstrip(".")]
    number = match["number"].replace(",", "")
    scale = (match["scale"] or "").lower()
    if len(number) > 20 or (scale in {"lakh", "crore"} and code != "INR"):
        return None
    amount = Decimal(number) * _SCALES[scale]
    if amount <= 0:
        return None
    return f"{code} {amount:,.2f}".removesuffix(".00")


def parse_amount(text: str) -> str | None:
    match = _AMOUNT.fullmatch(text.strip())
    return _value(match) if match else None


def investment_in_query(text: str) -> str | None:
    """Keep the original spelling for the answer log. Reject competing budgets."""
    found = {}
    for match in _AMOUNT.finditer(text):
        value = _value(match)
        if not value or _PRICE.search(text[:match.start()]):
            continue
        if re.match(r"\s*(?:per share|a share|/share)\b", text[match.end():], re.I):
            continue
        found[value] = match[0]
    return next(iter(found.values())) if len(found) == 1 else None
