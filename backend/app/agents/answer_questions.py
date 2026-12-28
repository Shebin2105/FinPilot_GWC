"""Bind explicit question constraints before selecting or explaining evidence."""
from dataclasses import dataclass
import re

from app.models.assessment import AnswerContext, Signal


@dataclass(frozen=True)
class Measure:
    key: str
    label: str
    pattern: str


MEASURES = (
    Measure("eps", "earnings per share", r"eps|earnings per share"),
    Measure("earnings", "net income", r"net income|net profit"),
    Measure("net_margin", "net margin", r"net (?:profit )?margin"),
    Measure("margin", "operating margin", r"operating margin"),
    Measure("free_cash", "free cash flow", r"free cash flow|fcf"),
    Measure("cash", "operating cash flow", r"operating cash flow|cash from operations|ocf"),
    Measure("drawdown", "maximum drawdown", r"drawdown"),
    Measure("volatility", "volatility", r"volatility"),
    Measure("pe", "trailing P/E", r"(?<!forward )(?<!fwd )(?:trailing )?p/e"),
    Measure("model", "model fair value", r"fair value|intrinsic value|dcf"),
    Measure("forward_pe", "forward P/E", r"(?:forward|fwd) p/e"),
    Measure("gross_margin", "gross margin", r"gross margin"),
    Measure("roe", "return on equity", r"roe|return on equity"),
    Measure("beta", "beta", r"beta"),
    Measure("macd", "MACD", r"macd"),
)


def measures(question: str) -> dict[str, str]:
    return {
        rule.key: rule.label for rule in MEASURES
        if re.search(rf"\b(?:{rule.pattern})\b", question, re.I)
    }


def requested_years(question: str) -> tuple[int, ...]:
    # Avoid reading a four-digit investment amount as a reporting period.
    years = re.findall(
        r"\b(?:fy\s*|fiscal (?:year )?|in |for |during |from |vs\.? |and |to |of |q[1-4] )"
        r"((?:19|20)\d{2})\b(?!\s*(?:rs|rupees?|inr|usd|dollars?|shares))",
        question, re.I,
    )
    return tuple(dict.fromkeys(map(int, years)))


def period_question(question: str) -> bool:
    return bool(re.search(r"\b(?:growth|change|increase|decrease|grew|fall|fell|decline|qoq|yoy|compare)\b", question, re.I))


def supports_question(context: AnswerContext, signal: Signal) -> bool:
    if context.investment:
        return True
    specific = measures(context.question)
    if specific and signal.key not in specific:
        # Related figures can still appear as context below the direct answer.
        return False
    if signal.key == "model" and re.search(r"\bdcf\b", context.question, re.I):
        if "DCF" not in signal.fact:
            return False
    if signal.topic in {"earnings", "sales", "profitability", "cash", "debt", "liquidity"}:
        if period_question(context.question) and signal.basis not in {"comparison", "calculated_change"}:
            return False
    return True


def relationship(choices: dict[str, Signal]) -> str:
    """Only relate changes that share an interval and frequency."""
    profit = choices.get("earnings")
    cash = choices.get("cash")
    sales = choices.get("sales")
    margin = choices.get("margin")

    def aligned(first, second):
        return bool(
            first and second and first.period and first.period == second.period
            and first.basis == second.basis == "comparison"
        )

    free = choices.get("free_cash")
    if aligned(profit, free) and profit.direction == "support" and free.direction == "concern":
        return "Earnings improved while free cash flow came under pressure. Check whether the growth can fund its own capital needs."
    if aligned(profit, cash):
        if profit.direction == cash.direction == "support":
            return "Earnings and operating cash flow improved together, supporting the quality of the reported growth."
        if profit.direction == "support" and cash.direction == "concern":
            return "Better earnings are not matched by equally reassuring operating cash flow. Check cash conversion."
        if profit.direction == "concern" and cash.direction == "support":
            return "Operating cash improved despite pressure on earnings. Check how much came from working capital."
    if aligned(sales, margin):
        if sales.direction == margin.direction == "support":
            return "Higher revenue came with a wider operating margin, strengthening the operating case."
        if sales.direction == "support" and margin.direction == "concern":
            return "Sales growth alone is less persuasive while operating margins are under pressure."
    return ""


def decision_reason(context: AnswerContext, choices: dict[str, Signal]) -> str:
    profile = context.profile
    goal = (profile.goal or "").lower()
    horizon = profile.horizon
    if re.search(r"income|dividend", goal) and "dividend" not in choices:
        return "The income case needs evidence of sustainable distributions."
    if re.search(r"preserv|protection", goal):
        return "The stated capital-preservation goal makes downside and recovery time especially important."
    if horizon and re.search(r"weeks?|months?|days?|short", horizon, re.I) and "event" not in choices:
        return "No verified event establishes when the investment case might play out within this window."
    return relationship(choices)


def assessment_gaps(context: AnswerContext, choices: dict[str, Signal]) -> list[str]:
    notes = []
    if re.search(r"\b(?:dividend|income)\b", context.profile.goal or "", re.I) and "dividend" not in choices:
        notes.append("The evidence cannot establish recurring income for the stated goal.")
    missing = [label for key, label in measures(context.question).items() if key not in choices]
    if missing:
        notes.append("No verified answer for " + ", ".join(missing) + ". Related measures are context only.")
    if not context.investment and period_question(context.question):
        related = [item for item in choices.values() if item.topic in context.topics]
        if related and not any(item.basis in {"comparison", "calculated_change"} for item in related):
            notes.append("A comparable prior period is needed to establish the requested change.")
    if context.investment and re.search(r"preserv|protection", context.profile.goal or "", re.I):
        notes.append("Principal is exposed to loss even if the modeled price suggests a discount.")
    return notes
